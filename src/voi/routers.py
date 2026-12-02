from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .fusion import fuse_logits_np

CHEAP = ["max_prob", "margin", "norm_entropy"]
PAID = ["log_roi_area", "laplacian_var", "local_contrast"]
ROI_ONLY = ["log_roi_area"]


def resolve_routers(routers, fusion_mode="mean"):
    """Resolve either a single Routers instance or a per-mode mapping."""
    if isinstance(routers, dict):
        if fusion_mode in routers:
            return routers[fusion_mode]
        return next(iter(routers.values()))
    return routers


def cheap(logits):
    z = np.atleast_2d(logits).astype(np.float64)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    top = np.sort(p, axis=1)[:, -2:]
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=1)
    norm_entropy = entropy / np.log(p.shape[1])
    return np.column_stack((top[:, 1], top[:, 1] - top[:, 0], norm_entropy))


def examples(table, cache, conditions, fusion_modes=None, locked_taus=None, primary_fusion="mean"):
    modes = tuple(fusion_modes) if fusion_modes is not None else ("mean",)
    if primary_fusion not in modes:
        modes = (*modes, primary_fusion)
    taus = locked_taus or {}
    blocks = []
    for condition, (m0, m15) in conditions.items():
        l0, q = cache[0, m0]
        l15, _ = cache[15, m15]
        b = table.copy()
        b["condition"] = condition
        b["p0"] = l0.argmax(1)
        b["p15"] = l15.argmax(1)
        y = b.class_id.to_numpy()
        p0_correct = (b["p0"].to_numpy() == y).astype(int)
        for mode in modes:
            zf = fuse_logits_np(l0, l15, mode=mode, tau=float(taus.get(mode, 2.0)))
            pf_m = zf.argmax(1)
            b[f"pf_{mode}"] = pf_m
            b[f"gain_{mode}"] = (pf_m == y).astype(int) - p0_correct
        b["pf"] = b[f"pf_{primary_fusion}"]
        b["gain"] = b[f"gain_{primary_fusion}"]
        b[CHEAP] = cheap(l0)
        b[PAID] = q
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


def _poly2_features(x):
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    x0, x1, x2 = arr[:, 0], arr[:, 1], arr[:, 2]
    return np.column_stack((x0, x1, x2, x0 * x0, x1 * x1, x2 * x2, x0 * x1, x0 * x2, x1 * x2))


def _interact_xq_features(xq):
    arr = np.atleast_2d(np.asarray(xq, dtype=np.float64))
    x = arr[:, :3]
    q = arr[:, 3:]
    inter = (x[:, :, None] * q[:, None, :]).reshape(len(arr), -1)
    return np.hstack((x, q, inter))


class FastLinear:
    """Compiled StandardScaler + Ridge predictor using pure NumPy for batch-1 speed."""

    def __init__(self, weights, bias, transform=None):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.transform = transform

    @classmethod
    def from_pipeline(cls, pipe, transform=None):
        scaler = pipe.named_steps["standardscaler"]
        reg = pipe.named_steps["ridge"]
        scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
        weights = np.asarray(reg.coef_, dtype=np.float64) / scale
        bias = float(reg.intercept_ - np.dot(scaler.mean_, weights))
        return cls(weights=weights, bias=bias, transform=transform)

    def predict(self, x):
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.transform is not None:
            arr = self.transform(arr)
        return np.sum(arr * self.weights, axis=1) + self.bias


class _RidgeBuilder:
    def __init__(self, alpha, transform=None):
        self.alpha = float(alpha)
        self.transform = transform

    def fit(self, x, y):
        arr = self.transform(x) if self.transform is not None else np.atleast_2d(np.asarray(x, dtype=np.float64))
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(arr, y)
        return FastLinear.from_pipeline(pipe, transform=self.transform)


def ridge(alpha):
    return _RidgeBuilder(alpha)


def ridge_gate(alpha):
    return _RidgeBuilder(alpha, transform=_poly2_features)


def ridge_interact(alpha):
    return _RidgeBuilder(alpha, transform=_interact_xq_features)


class FastMLP:
    """Compiled StandardScaler + 1-hidden-layer ReLU MLPRegressor using pure NumPy."""

    def __init__(self, mean, scale, w0, b0, w1, b1):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.w0 = np.asarray(w0, dtype=np.float64)
        self.b0 = np.asarray(b0, dtype=np.float64)
        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)

    @classmethod
    def from_pipeline(cls, pipe):
        scaler = pipe.named_steps["standardscaler"]
        mlp = pipe.named_steps["mlpregressor"]
        scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
        return cls(
            mean=scaler.mean_,
            scale=scale,
            w0=mlp.coefs_[0],
            b0=mlp.intercepts_[0],
            w1=mlp.coefs_[1],
            b1=mlp.intercepts_[1],
        )

    def predict(self, x):
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        z = (arr - self.mean) / self.scale
        h = np.maximum(0.0, np.sum(z[:, :, None] * self.w0[None, :, :], axis=1) + self.b0)
        return np.sum(h * self.w1[:, 0], axis=1) + float(self.b1[0])


def _fit_mlp_u(x, y, seed):
    pipe = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", alpha=1e-2, max_iter=2000, random_state=seed),
    ).fit(x, y)
    return FastMLP.from_pipeline(pipe)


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
    alpha_g0: float | None = None
    alpha_g1_roi: float | None = None
    seed: int | None = None
    fusion_mode: str = "mean"

    def offline(self, table, suffix=""):
        x = table[CHEAP].to_numpy()
        g0 = self.g0.predict(x)
        g1 = g0 if self.g1 is None else self.g1.predict(table[CHEAP + PAID].to_numpy())
        g1_roi = self.g1_roi.predict(table[CHEAP + ROI_ONLY].to_numpy())
        mlp_u = self.mlp_u.predict(x)
        gate = np.zeros(len(x), dtype=np.float64) if self.gate is None else self.gate.predict(x)
        if suffix:
            return table.assign(**{
                f"g0_{suffix}": g0,
                f"g1_roi_{suffix}": g1_roi,
                f"mlp_u_{suffix}": mlp_u,
            })
        d0 = g0 > self.defer_cost
        d1 = g1 > self.defer_cost
        d1_roi = g1_roi > self.defer_cost
        out = table.assign(
            g0=g0, g1=g1, g1_roi=g1_roi,
            mlp_u=mlp_u,
            gate=gate,
            d0=d0, d1=d1, d1_roi=d1_roi,
        )
        out["v"] = (d1.astype(int) - d0.astype(int)) * (out.gain - self.defer_cost)
        return out


def offline_all_modes(table, routers_by_mode, primary_fusion):
    """Attach primary router columns plus per-fusion-mode zero-cost router predictions."""
    out = routers_by_mode[primary_fusion].offline(table)
    for mode, r_obj in routers_by_mode.items():
        out = r_obj.offline(out, suffix=mode)
    return out


def _eval_per_condition_topk(scores_cal, dev_cal, pf_col, defer_budget):
    """Evaluate top-k deferral accuracy per condition on dev_cal and pool equally across conditions."""
    from .fixed_budget import budget_k, select_topk_mask

    if len(dev_cal) == 0:
        return 0.0, 0
    work = dev_cal.assign(_score=np.asarray(scores_cal, dtype=np.float64))
    if "condition" not in work.columns:
        k_def = budget_k(len(work), defer_budget)
        mask = select_topk_mask(work["_score"].to_numpy(), work["track_id"].to_numpy(), k_def)
        pred = np.where(mask, work[pf_col].to_numpy(), work["p0"].to_numpy())
        return float(np.mean(pred == work["class_id"].to_numpy())), int(mask.sum())

    cond_accs = []
    total_defers = 0
    for _, cond_df in work.groupby("condition", sort=True):
        k_c = budget_k(len(cond_df), defer_budget)
        mask_c = select_topk_mask(cond_df["_score"].to_numpy(), cond_df["track_id"].to_numpy(), k_c)
        pred_c = np.where(mask_c, cond_df[pf_col].to_numpy(), cond_df["p0"].to_numpy())
        cond_accs.append(float(np.mean(pred_c == cond_df["class_id"].to_numpy())))
        total_defers += int(mask_c.sum())
    return float(np.mean(cond_accs)), int(total_defers)


def select_zero_cost_routers(dev_fit, dev_cal, cfg, seed, costs_ms, fusion_mode="mean"):
    """Fit zero-cost routers on dev_fit and select alpha separately for g0 and g1_roi on dev_cal."""
    gain_col = f"gain_{fusion_mode}" if f"gain_{fusion_mode}" in dev_fit.columns else "gain"
    pf_col = f"pf_{fusion_mode}" if f"pf_{fusion_mode}" in dev_cal.columns else "pf"
    lam = float(cfg["cost_per_ms"])
    defer_cost = lam * float(costs_ms["defer"])
    alphas = [float(v) for v in cfg.get("alpha_grid") or [cfg["ridge_alpha"]]]
    defer_budget = float(cfg.get("defer_budget", 0.10))

    x_fit = dev_fit[CHEAP].to_numpy()
    x_roi_fit = dev_fit[CHEAP + ROI_ONLY].to_numpy()
    y_fit = dev_fit[gain_col].to_numpy()

    x_cal = dev_cal[CHEAP].to_numpy()
    x_roi_cal = dev_cal[CHEAP + ROI_ONLY].to_numpy()

    mlp_u = _fit_mlp_u(x_fit, y_fit, seed)

    records = []
    best_g0_key = None
    best_g0 = None
    best_alpha_g0 = alphas[0]

    best_roi_key = None
    best_g1_roi = None
    best_alpha_roi = alphas[0]

    for alpha in alphas:
        g0 = ridge(alpha).fit(x_fit, y_fit)
        g1_roi = ridge(alpha).fit(x_roi_fit, y_fit)
        acc_g0, defers_g0 = _eval_per_condition_topk(g0.predict(x_cal), dev_cal, pf_col, defer_budget)
        acc_roi, defers_roi = _eval_per_condition_topk(g1_roi.predict(x_roi_cal), dev_cal, pf_col, defer_budget)
        records.append({
            "seed": int(seed),
            "fusion_mode": str(fusion_mode),
            "alpha": float(alpha),
            "acc_g0": acc_g0,
            "acc_g0_roi": acc_roi,
            "defers_g0": defers_g0,
            "defers_g0_roi": defers_roi,
            "defers": defers_g0,
            "selection_rule": "per_condition_topk",
            "selected_g0": False,
            "selected_g0_roi": False,
        })
        key_g0 = (-acc_g0, alpha)
        if best_g0_key is None or key_g0 < best_g0_key:
            best_g0_key = key_g0
            best_g0 = g0
            best_alpha_g0 = float(alpha)

        key_roi = (-acc_roi, alpha)
        if best_roi_key is None or key_roi < best_roi_key:
            best_roi_key = key_roi
            best_g1_roi = g1_roi
            best_alpha_roi = float(alpha)

    for rec in records:
        if rec["alpha"] == float(best_alpha_g0):
            rec["selected_g0"] = True
        if rec["alpha"] == float(best_alpha_roi):
            rec["selected_g0_roi"] = True

    routers = Routers(
        g0=best_g0,
        g1=None,
        g1_roi=best_g1_roi,
        mlp_u=mlp_u,
        gate=None,
        defer_cost=float(defer_cost),
        lam=lam,
        alpha=float(best_alpha_g0),
        alpha_g0=float(best_alpha_g0),
        alpha_g1_roi=float(best_alpha_roi),
        seed=int(seed),
        fusion_mode=str(fusion_mode),
    )
    return routers, records


def fit(dev_fit, cfg, seed, defer_cost, lam=None, alpha=None, mlp_u=None):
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
        b = ridge_interact(alpha).fit(xq[learn], y[learn]).predict(xq[held]) > defer_cost
        v[held] = (b.astype(int) - a.astype(int)) * (y[held] - defer_cost)
    gate = ridge_gate(alpha).fit(x, v)
    g0 = ridge(alpha).fit(x, y)
    g1 = ridge_interact(alpha).fit(xq, y)
    g1_roi = ridge(alpha).fit(x_roi, y)
    mlp_u = _fit_mlp_u(x, y, seed) if mlp_u is None else mlp_u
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

    mlp_u = _fit_mlp_u(dev_fit[CHEAP].to_numpy(), dev_fit.gain.to_numpy(), seed)
    records = []
    best = None
    best_routers = None
    for lam in lambdas:
        defer_cost = lam * float(costs_ms["defer"])
        q_cost = lam * float(costs_ms["quality"])
        for alpha in alphas:
            routers = fit(dev_fit, cfg, seed, defer_cost, lam=lam, alpha=alpha, mlp_u=mlp_u)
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
                key = (0, -mean_acc, -mean_utility, est_extra_ms, alpha, -lam)
            else:
                key = (1, overshoot_ms, -mean_acc, alpha, -lam)
            if best is None or key < best:
                best = key
                best_routers = routers
    return best_routers, records
