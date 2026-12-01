from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHEAP = ["max_prob", "margin", "norm_entropy"]
PAID = ["log_roi_area", "laplacian_var", "local_contrast"]
ROI_ONLY = ["log_roi_area"]


def cheap(logits):
    z = np.atleast_2d(logits).astype(np.float64)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    top = np.sort(p, axis=1)[:, -2:]
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=1)
    norm_entropy = entropy / np.log(p.shape[1])
    return np.column_stack((top[:, 1], top[:, 1] - top[:, 0], norm_entropy))


def examples(table, cache, conditions):
    blocks = []
    for condition, (m0, m15) in conditions.items():
        l0, q = cache[0, m0]
        l15, _ = cache[15, m15]
        b = table.copy()
        b["condition"] = condition
        b["p0"], b["p15"], b["pf"] = l0.argmax(1), l15.argmax(1), (l0 + l15).argmax(1)
        b[CHEAP] = cheap(l0)
        b[PAID] = q
        b["gain"] = (b.pf == b.class_id).astype(int) - (b.p0 == b.class_id).astype(int)
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


@dataclass
class Routers:
    g0: object
    g1: object
    g1_roi: object
    mlp_u: object
    gate: object
    defer_cost: float
    lam: float
    alpha: float

    def offline(self, table):
        x = table[CHEAP].to_numpy()
        g0 = self.g0.predict(x)
        g1 = self.g1.predict(table[CHEAP + PAID].to_numpy())
        g1_roi = self.g1_roi.predict(table[CHEAP + ROI_ONLY].to_numpy())
        d0 = g0 > self.defer_cost
        d1 = g1 > self.defer_cost
        d1_roi = g1_roi > self.defer_cost
        out = table.assign(
            g0=g0, g1=g1, g1_roi=g1_roi,
            mlp_u=self.mlp_u.predict(x),
            gate=self.gate.predict(x),
            d0=d0, d1=d1, d1_roi=d1_roi,
        )
        out["v"] = (d1.astype(int) - d0.astype(int)) * (out.gain - self.defer_cost)
        return out


def fit(dev_fit, cfg, seed, defer_cost, lam=None, alpha=None):
    lam = float(cfg["cost_per_ms"] if lam is None else lam)
    alpha = float(cfg["ridge_alpha"] if alpha is None else alpha)
    x = dev_fit[CHEAP].to_numpy()
    xq = dev_fit[CHEAP + PAID].to_numpy()
    x_roi = dev_fit[CHEAP + ROI_ONLY].to_numpy()
    y = dev_fit.gain.to_numpy()
    groups = dev_fit.track_id
    folds = min(int(cfg["folds"]), groups.nunique())
    if folds < 2:
        raise ValueError("Cross-fitting needs at least two distinct dev_fit tracks")
    v = np.empty(len(y), dtype=np.float64)
    for learn, held in GroupKFold(folds).split(x, y, groups):
        a = ridge(alpha).fit(x[learn], y[learn]).predict(x[held]) > defer_cost
        b = ridge(alpha).fit(xq[learn], y[learn]).predict(xq[held]) > defer_cost
        v[held] = (b.astype(int) - a.astype(int)) * (y[held] - defer_cost)
    gate = ridge(alpha).fit(x, v)
    g0 = ridge(alpha).fit(x, y)
    g1 = ridge(alpha).fit(xq, y)
    g1_roi = ridge(alpha).fit(x_roi, y)
    mlp_u = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", max_iter=500, random_state=seed),
    ).fit(x, y)
    return Routers(g0=g0, g1=g1, g1_roi=g1_roi, mlp_u=mlp_u, gate=gate,
                   defer_cost=float(defer_cost), lam=lam, alpha=alpha)


def _budget_mask(scores, ids, k, floor=-np.inf):
    order = sorted(zip(scores, ids), key=lambda a: (-a[0], a[1]))
    count = min(k, sum(score > floor for score, _ in order))
    while 0 < count < len(order) and order[count - 1] == order[count]:
        count -= 1
    if count == 0:
        return np.zeros(len(scores), dtype=bool)
    cutoff, tie = order[count - 1]
    return (scores > cutoff) | ((scores == cutoff) & (ids <= tie))


def select_hyperparams(dev_fit, dev_cal, cfg, seed, costs_ms):
    lambdas = [float(v) for v in cfg.get("lambda_grid") or [cfg["cost_per_ms"]]]
    alphas = [float(v) for v in cfg.get("alpha_grid") or [cfg["ridge_alpha"]]]
    k_acq = int(len(dev_cal) * cfg["acquire_budget"])
    k_def = min(len(dev_cal), max(1, int(round(len(dev_cal) * cfg.get("defer_budget", 0.10))))) if len(dev_cal) else 0
    conf_defer_mask = _budget_mask(-dev_cal.max_prob.to_numpy(), dev_cal.track_id.to_numpy(), k_def)
    conf_extra_ms = float(conf_defer_mask.mean() * float(costs_ms["defer"])) if len(dev_cal) else 0.0

    records = []
    best = None
    best_routers = None
    for lam in lambdas:
        defer_cost = lam * float(costs_ms["defer"])
        q_cost = lam * float(costs_ms["quality"])
        for alpha in alphas:
            routers = fit(dev_fit, cfg, seed, defer_cost, lam=lam, alpha=alpha)
            cal = routers.offline(dev_cal)
            scores = cal.gate.to_numpy()
            ids = cal.track_id.to_numpy()
            acquire = _budget_mask(scores, ids, k_acq, floor=q_cost)
            defer = np.where(acquire, cal.d1.to_numpy(), cal.d0.to_numpy())
            pred = np.where(defer, cal.pf.to_numpy(), cal.p0.to_numpy())
            correct = (pred == cal.class_id.to_numpy()).astype(float)
            est_cost_ms = (float(costs_ms["gate"])
                           + acquire.astype(float) * float(costs_ms["quality"])
                           + defer.astype(float) * float(costs_ms["defer"]))
            est_extra_ms = float(np.mean(est_cost_ms))
            mean_utility = float(np.mean(correct - lam * est_cost_ms))
            mean_acc = float(np.mean(correct))
            feasible = bool(est_extra_ms <= conf_extra_ms + 1e-12)
            overshoot_ms = float(max(0.0, est_extra_ms - conf_extra_ms))
            records.append({
                "lam": lam,
                "alpha": alpha,
                "mean_accuracy": mean_acc,
                "mean_utility": mean_utility,
                "est_extra_ms": est_extra_ms,
                "conf_extra_ms": conf_extra_ms,
                "feasible": feasible,
                "overshoot_ms": overshoot_ms,
                "acquisitions": int(acquire.sum()),
                "defers": int(defer.sum()),
            })
            if feasible:
                key = (0, -mean_acc, est_extra_ms, alpha, -lam)
            else:
                key = (1, overshoot_ms, -mean_acc, alpha, -lam)
            if best is None or key < best:
                best = key
                best_routers = routers
    return best_routers, records
