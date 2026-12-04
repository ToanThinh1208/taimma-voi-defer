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
CROP_ONLY = ["log_crop_area"]

PROPOSAL_ROUTER_SPECS = {
    "confidence": {"label": "Confidence", "kind": "heuristic", "features": ["max_prob"], "role": "protocol"},
    "margin": {"label": "Margin", "kind": "heuristic", "features": ["margin"], "role": "protocol"},
    "max_logit_norm": {"label": "Max-logit chuẩn hóa", "kind": "heuristic", "features": ["max_logit_norm"], "role": "protocol"},
    "g0": {"label": "Ridge xác suất (g0)", "kind": "ridge", "features": ["max_prob", "margin", "norm_entropy"], "role": "protocol"},
    "g1_roi": {"label": "Ridge + ROI (g1_roi)", "kind": "ridge", "features": ["max_prob", "margin", "norm_entropy", "log_roi_area"], "role": "protocol"},
    "ridge_roi_only": {"label": "Ridge chỉ ROI", "kind": "ridge", "features": ["log_roi_area"], "role": "protocol"},
    "ridge_crop": {"label": "Ridge + crop", "kind": "ridge", "features": ["max_prob", "margin", "norm_entropy", "log_crop_area"], "role": "protocol"},
    "g1_roi_interact": {
        "label": "Ridge + ROI + ROI×Margin",
        "kind": "ridge_interaction",
        "features": ["max_prob", "margin", "norm_entropy", "log_roi_area"],
        "interaction_pair": ("log_roi_area", "margin"),
        "role": "exploratory_post_review",
    },
    "ridge_crop_interact": {
        "label": "Ridge + crop + crop×Margin",
        "kind": "ridge_interaction",
        "features": ["max_prob", "margin", "norm_entropy", "log_crop_area"],
        "interaction_pair": ("log_crop_area", "margin"),
        "role": "exploratory_post_review",
    },
    "ridge_no_p": {"label": "Ridge bỏ P (M/H)", "kind": "ridge", "features": ["margin", "norm_entropy"], "role": "protocol"},
    "ridge_no_m": {"label": "Ridge bỏ M (P/H)", "kind": "ridge", "features": ["max_prob", "norm_entropy"], "role": "protocol"},
    "ridge_no_h": {"label": "Ridge bỏ H (P/M)", "kind": "ridge", "features": ["max_prob", "margin"], "role": "protocol"},
}
PROPOSAL_LEARNED_ROUTERS = (
    "g0",
    "g1_roi",
    "ridge_roi_only",
    "ridge_crop",
    "g1_roi_interact",
    "ridge_crop_interact",
    "ridge_no_p",
    "ridge_no_m",
    "ridge_no_h",
)
PROPOSAL_CORE_ROUTERS = (
    "confidence",
    "margin",
    "max_logit_norm",
    "g0",
    "g1_roi",
    "ridge_roi_only",
    "ridge_crop",
    "ridge_no_p",
    "ridge_no_m",
    "ridge_no_h",
)
PROPOSAL_INTERACTION_ROUTERS = (
    "g0",
    "g1_roi",
    "g1_roi_interact",
    "ridge_crop",
    "ridge_crop_interact",
)
PROPOSAL_ALL_ROUTERS = ("confidence", "margin", "max_logit_norm", *PROPOSAL_LEARNED_ROUTERS)
PROPOSAL_DISPLAY_LABELS = {
    "random_expected": "Random (kỳ vọng)",
    **{k: v["label"] for k, v in PROPOSAL_ROUTER_SPECS.items()},
    "oracle": "Oracle",
    "oracle_shared": "Oracle chung",
    "oracle_separate": "Oracle riêng",
    "frame0": "F0 only",
    "frame15": "F15 only",
    "always_both": "Always Both",
}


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


def _append_standardized_interaction(x, interaction: dict) -> np.ndarray:
    """Append standardized pairwise interaction (z_a * z_b) using dev_fit statistics."""
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    idx_a = int(interaction["idx_a"])
    idx_b = int(interaction["idx_b"])
    scale_a = float(interaction["scale_a"]) or 1.0
    scale_b = float(interaction["scale_b"]) or 1.0
    za = (arr[:, idx_a] - float(interaction["mean_a"])) / scale_a
    zb = (arr[:, idx_b] - float(interaction["mean_b"])) / scale_b
    return np.column_stack((arr, za * zb))


class FastLinear:
    """Compiled StandardScaler + Ridge predictor using pure NumPy for batch-1 speed."""

    def __init__(self, weights, bias, transform=None, interaction: dict | None = None):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.transform = transform
        self.interaction = None if interaction is None else {
            "idx_a": int(interaction["idx_a"]),
            "idx_b": int(interaction["idx_b"]),
            "mean_a": float(interaction["mean_a"]),
            "scale_a": float(interaction["scale_a"]),
            "mean_b": float(interaction["mean_b"]),
            "scale_b": float(interaction["scale_b"]),
        }

    @classmethod
    def from_pipeline(cls, pipe, transform=None, interaction: dict | None = None):
        scaler = pipe.named_steps["standardscaler"]
        reg = pipe.named_steps["ridge"]
        scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
        weights = np.asarray(reg.coef_, dtype=np.float64) / scale
        bias = float(reg.intercept_ - np.dot(scaler.mean_, weights))
        return cls(weights=weights, bias=bias, transform=transform, interaction=interaction)

    def predict(self, x):
        arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if self.transform is not None:
            arr = self.transform(arr)
        if self.interaction is not None:
            arr = _append_standardized_interaction(arr, self.interaction)
        return np.sum(arr * self.weights, axis=1) + self.bias


def fit_ridge_with_interaction(x_fit, y_fit, alpha: float, idx_a: int, idx_b: int) -> FastLinear:
    """Fit StandardScaler + Ridge with one pairwise interaction standardized solely on x_fit."""
    arr = np.atleast_2d(np.asarray(x_fit, dtype=np.float64))
    y_arr = np.asarray(y_fit, dtype=np.float64)
    col_a = arr[:, int(idx_a)]
    col_b = arr[:, int(idx_b)]
    std_a = float(np.std(col_a))
    std_b = float(np.std(col_b))
    interaction = {
        "idx_a": int(idx_a),
        "idx_b": int(idx_b),
        "mean_a": float(np.mean(col_a)),
        "scale_a": 1.0 if std_a == 0.0 else std_a,
        "mean_b": float(np.mean(col_b)),
        "scale_b": 1.0 if std_b == 0.0 else std_b,
    }
    x_aug = _append_standardized_interaction(arr, interaction)
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha))).fit(x_aug, y_arr)
    return FastLinear.from_pipeline(pipe, interaction=interaction)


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


def max_logit_norm_score(logits0) -> np.ndarray:
    """Compute -max(z0) / max(||z0||_2, 1e-12) directly from Frame-0 logits."""
    z = np.atleast_2d(np.asarray(logits0, dtype=np.float64))
    norms = np.maximum(np.linalg.norm(z, axis=1), 1e-12)
    return -np.max(z, axis=1) / norms


def extract_frame0_features(logits0, log_roi_area=None, log_crop_area=None) -> pd.DataFrame:
    """Pure Frame-0 feature extractor (strictly isolated from labels and Frame-15)."""
    z0 = np.atleast_2d(np.asarray(logits0, dtype=np.float64))
    ch = cheap(z0)
    data = {
        "max_prob": ch[:, 0],
        "margin": ch[:, 1],
        "norm_entropy": ch[:, 2],
        "max_logit_norm": max_logit_norm_score(z0),
    }
    if log_roi_area is not None:
        data["log_roi_area"] = np.asarray(log_roi_area, dtype=np.float64)
    if log_crop_area is not None:
        data["log_crop_area"] = np.asarray(log_crop_area, dtype=np.float64)
    return pd.DataFrame(data)


def compute_fusion_targets(logits0, logits15, class_ids, fusion_mode="mean", tau=1.0) -> pd.DataFrame:
    """Compute F0/F15/fusion predictions and gain target g = 1[fusion correct] - 1[F0 correct]."""
    z0 = np.atleast_2d(np.asarray(logits0, dtype=np.float32))
    z15 = np.atleast_2d(np.asarray(logits15, dtype=np.float32))
    y = np.asarray(class_ids, dtype=np.int64)
    zf = fuse_logits_np(z0, z15, mode=fusion_mode, tau=float(tau))
    p0 = z0.argmax(axis=1).astype(np.int64)
    p15 = z15.argmax(axis=1).astype(np.int64)
    pf = zf.argmax(axis=1).astype(np.int64)
    p0_ok = (p0 == y).astype(np.int64)
    p15_ok = (p15 == y).astype(np.int64)
    pf_ok = (pf == y).astype(np.int64)
    return pd.DataFrame({
        "p0": p0,
        "p15": p15,
        "pf": pf,
        "p0_correct": p0_ok,
        "p15_correct": p15_ok,
        "pf_correct": pf_ok,
        "gain": (pf_ok - p0_ok).astype(np.int64),
    })


@dataclass
class ProposalRouterBundle:
    """Collection of all 7 learned Frame-0 Ridge routers + 3 heuristic scorers."""

    predictors: dict[str, FastLinear]
    selected_alphas: dict[str, float]
    fold: int
    seed: int
    fusion_mode: str = "mean"
    alpha_tie_rule: str = "smallest_alpha"

    @property
    def g0(self):
        return self.predictors.get("g0")

    @property
    def g1_roi(self):
        return self.predictors.get("g1_roi")

    @property
    def g1(self):
        return None

    @property
    def mlp_u(self):
        return None

    @property
    def gate(self):
        return None

    @property
    def defer_cost(self) -> float:
        return 0.0

    @property
    def lam(self) -> float:
        return 0.0

    def score_frame0(self, feat_df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Compute priority scores (higher = higher priority to defer) strictly from Frame-0 features."""
        scores = {
            "confidence": -feat_df["max_prob"].to_numpy(dtype=np.float64),
            "margin": -feat_df["margin"].to_numpy(dtype=np.float64),
            "max_logit_norm": feat_df["max_logit_norm"].to_numpy(dtype=np.float64),
        }
        for key in PROPOSAL_LEARNED_ROUTERS:
            if key not in self.predictors:
                continue
            cols = PROPOSAL_ROUTER_SPECS[key]["features"]
            scores[key] = self.predictors[key].predict(feat_df[cols].to_numpy(dtype=np.float64))
        return scores

    def score_single(
        self,
        router_key: str,
        x_cheap,
        log_roi_area: float = 0.0,
        log_crop_area: float = 0.0,
        logits0=None,
    ) -> float:
        """Score a single track using identical features to offline batch evaluation."""
        x_arr = np.atleast_2d(np.asarray(x_cheap, dtype=np.float64))
        p_val, m_val, h_val = float(x_arr[0, 0]), float(x_arr[0, 1]), float(x_arr[0, 2])
        if router_key == "confidence":
            return -p_val
        if router_key == "margin":
            return -m_val
        if router_key == "entropy":
            return h_val
        if router_key == "max_logit_norm":
            if logits0 is None:
                raise ValueError("max_logit_norm requires logits0 for single-track scoring")
            return float(max_logit_norm_score(logits0)[0])
        canon = {"ridge_basic": "g0", "g0_roi": "g1_roi"}.get(router_key, router_key)
        if canon not in self.predictors:
            raise ValueError(f"Unknown or uncalibrated proposal router: {router_key}")
        feat_map = {
            "max_prob": p_val,
            "margin": m_val,
            "norm_entropy": h_val,
            "log_roi_area": float(log_roi_area),
            "log_crop_area": float(log_crop_area),
        }
        cols = PROPOSAL_ROUTER_SPECS[canon]["features"]
        vec = np.array([[feat_map[c] for c in cols]], dtype=np.float64)
        return float(self.predictors[canon].predict(vec)[0])

    def to_dict(self) -> dict:
        return {
            "fold": int(self.fold),
            "seed": int(self.seed),
            "fusion_mode": str(self.fusion_mode),
            "alpha_tie_rule": str(self.alpha_tie_rule),
            "selected_alphas": {k: float(v) for k, v in self.selected_alphas.items()},
            "predictors": {
                k: {
                    "weights": pred.weights.tolist(),
                    "bias": float(pred.bias),
                    "interaction": pred.interaction,
                }
                for k, pred in self.predictors.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProposalRouterBundle":
        preds = {
            k: FastLinear(weights=v["weights"], bias=v["bias"], interaction=v.get("interaction"))
            for k, v in data["predictors"].items()
        }
        return cls(
            predictors=preds,
            selected_alphas={k: float(v) for k, v in data["selected_alphas"].items()},
            fold=int(data["fold"]),
            seed=int(data["seed"]),
            fusion_mode=str(data.get("fusion_mode", "mean")),
            alpha_tie_rule=str(data.get("alpha_tie_rule", "smallest_alpha")),
        )


def fit_proposal_routers(
    dev_fit_clean: pd.DataFrame,
    dev_cal_clean: pd.DataFrame,
    cfg: dict,
    fold: int,
    seed: int,
) -> tuple[ProposalRouterBundle, list[dict]]:
    """Fit all learned Ridge router variants on clean dev_fit and select alpha on clean dev_cal."""
    from .fixed_budget import budget_k, select_topk_mask

    if "condition" in dev_fit_clean.columns:
        conds_fit = set(dev_fit_clean["condition"].astype(str))
        if not conds_fit.issubset({"clean_clean"}):
            raise ValueError(f"Proposal router fit must use clean_clean only, got {sorted(conds_fit)}")
    if "condition" in dev_cal_clean.columns:
        conds_cal = set(dev_cal_clean["condition"].astype(str))
        if not conds_cal.issubset({"clean_clean"}):
            raise ValueError(f"Proposal router calibration must use clean_clean only, got {sorted(conds_cal)}")

    if not set(dev_fit_clean["track_id"].astype(str)).isdisjoint(set(dev_cal_clean["track_id"].astype(str))):
        raise ValueError("dev_fit_clean and dev_cal_clean must be track-disjoint")

    p_cfg = cfg.get("proposal", cfg)
    alphas = sorted(float(v) for v in (p_cfg.get("alpha_grid") or cfg.get("alpha_grid") or [0.1, 1.0, 10.0, 100.0]))
    defer_budget = float(p_cfg.get("defer_budget", cfg.get("defer_budget", 0.10)))
    fusion_mode = str(p_cfg.get("primary_fusion", "mean"))
    tie_rule = str(p_cfg.get("alpha_tie_rule", "smallest_alpha"))

    y_fit = dev_fit_clean["gain"].to_numpy(dtype=np.float64)
    y_cal = dev_cal_clean["class_id"].to_numpy(dtype=np.int64)
    p0_cal = dev_cal_clean["p0"].to_numpy(dtype=np.int64)
    pf_cal = dev_cal_clean["pf"].to_numpy(dtype=np.int64)
    ids_cal = dev_cal_clean["track_id"].to_numpy()
    tie_cal = dev_cal_clean["tie_break_key"].to_numpy() if "tie_break_key" in dev_cal_clean.columns else None
    k_cal = budget_k(len(dev_cal_clean), defer_budget)

    predictors: dict[str, FastLinear] = {}
    selected_alphas: dict[str, float] = {}
    records: list[dict] = []

    for r_key in PROPOSAL_LEARNED_ROUTERS:
        spec = PROPOSAL_ROUTER_SPECS[r_key]
        cols = spec["features"]
        missing_fit = [c for c in cols if c not in dev_fit_clean.columns]
        missing_cal = [c for c in cols if c not in dev_cal_clean.columns]
        if missing_fit or missing_cal:
            raise ValueError(
                f"Router {r_key!r} missing required feature columns: fit={missing_fit}, cal={missing_cal}"
            )
        x_fit = dev_fit_clean[cols].to_numpy(dtype=np.float64)
        x_cal = dev_cal_clean[cols].to_numpy(dtype=np.float64)
        if not (np.all(np.isfinite(x_fit)) and np.all(np.isfinite(x_cal))):
            raise ValueError(f"Router {r_key!r} received non-finite feature values")

        is_interaction = spec.get("kind") == "ridge_interaction"
        if is_interaction:
            pair_a, pair_b = spec["interaction_pair"]
            idx_a = cols.index(pair_a)
            idx_b = cols.index(pair_b)
        else:
            idx_a = idx_b = -1

        best_key = None
        best_pred = None
        best_alpha = alphas[0]

        for alpha in alphas:
            if is_interaction:
                pred_model = fit_ridge_with_interaction(x_fit, y_fit, alpha, idx_a, idx_b)
            else:
                pred_model = ridge(alpha).fit(x_fit, y_fit)
            scores_cal = pred_model.predict(x_cal)
            mask = select_topk_mask(scores_cal, ids_cal, k_cal, tie_keys=tie_cal)
            pred_cls = np.where(mask, pf_cal, p0_cal)
            cal_acc = float(np.mean(pred_cls == y_cal)) if len(y_cal) else 0.0
            records.append({
                "fold": int(fold),
                "seed": int(seed),
                "router": r_key,
                "label": spec["label"],
                "role": str(spec.get("role", "protocol")),
                "features": ",".join(cols) + (f"+({spec['interaction_pair'][0]}*{spec['interaction_pair'][1]})" if is_interaction else ""),
                "alpha": float(alpha),
                "cal_accuracy": cal_acc,
                "cal_defers": int(mask.sum()),
                "cal_k": int(k_cal),
                "cal_n": int(len(y_cal)),
                "tie_rule": tie_rule,
                "selected": False,
            })
            cand_key = (-round(cal_acc, 12), float(alpha))
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_pred = pred_model
                best_alpha = float(alpha)

        predictors[r_key] = best_pred
        selected_alphas[r_key] = float(best_alpha)
        for rec in records:
            if rec["router"] == r_key and rec["alpha"] == float(best_alpha):
                rec["selected"] = True

    bundle = ProposalRouterBundle(
        predictors=predictors,
        selected_alphas=selected_alphas,
        fold=int(fold),
        seed=int(seed),
        fusion_mode=fusion_mode,
        alpha_tie_rule=tie_rule,
    )
    return bundle, records
