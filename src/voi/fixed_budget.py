"""Exact fixed-budget top-k router evaluation under Mean Fusion."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_GIT_SHA = "e357f23906ac1623b1a6ab7634814ee2534a0747"
PRIMARY_FUSION = "mean"
PRIMARY_BUDGET = 0.10
PRIMARY_ROUTERS = ("confidence", "margin", "ridge_basic")
TABLE1_ROWS = ("random_expected", "confidence", "margin", "ridge_basic", "oracle")
TABLE1_LABELS = {
    "random_expected": "Random (kỳ vọng)",
    "confidence": "Confidence",
    "margin": "Margin",
    "ridge_basic": "Ridge",
    "oracle": "Oracle (cận trên)",
}
TABLE2_POLICIES = (
    "frame0",
    "frame15",
    "always_both__mean",
    "confidence__mean",
    "margin__mean",
    "ridge_basic__mean",
)
TABLE2_LABELS = {
    "frame0": "Frame-0",
    "frame15": "Frame-15 đơn lẻ",
    "always_both__mean": "Always Both",
    "confidence__mean": "Confidence",
    "margin__mean": "Margin",
    "ridge_basic__mean": "Ridge",
}
LOCKED_COMPARISONS = (
    ("margin", "confidence", "Margin−Confidence"),
    ("ridge_basic", "margin", "Ridge−Margin"),
)


def budget_k(n_tracks: int, budget: float = PRIMARY_BUDGET) -> int:
    """Compute exact integer top-k count for N tracks and budget fraction."""
    n = int(n_tracks)
    b = float(budget)
    if n < 0:
        raise ValueError(f"n_tracks must be non-negative, got {n}")
    if not (0.0 <= b <= 1.0):
        raise ValueError(f"budget must be in [0, 1], got {b}")
    return min(n, max(0, int(round(b * n))))


def tie_hash_u64(track_ids) -> np.ndarray:
    """Fixed label-independent uint64 hash per track ID for deterministic tie-breaking."""
    hashes = [
        int.from_bytes(hashlib.sha256(str(tid).encode("utf-8")).digest()[:8], "big")
        for tid in track_ids
    ]
    return np.asarray(hashes, dtype=np.uint64)


def rank_priorities(scores, track_ids) -> np.ndarray:
    """Assign strict priority ranks 0..N-1 (0 = highest priority to defer)."""
    scores_f64 = np.asarray(scores, dtype=np.float64)
    ids_arr = np.asarray(list(track_ids), dtype=object)
    if scores_f64.ndim != 1 or len(scores_f64) != len(ids_arr):
        raise ValueError("scores and track_ids must be 1D arrays of equal length")
    n = len(scores_f64)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(scores_f64)):
        raise ValueError("Router scores contain non-finite values")
    tie_hashes = tie_hash_u64(ids_arr)
    order = np.lexsort((np.arange(n, dtype=np.int64), tie_hashes, -scores_f64))
    prio = np.empty(n, dtype=np.int64)
    prio[order] = np.arange(n, dtype=np.int64)
    return prio


def select_topk_mask(scores, track_ids, k: int) -> np.ndarray:
    """Select exact top-k tracks using Frame-0 score and deterministic hash tie-break."""
    scores_f64 = np.asarray(scores, dtype=np.float64)
    n = len(scores_f64)
    k_int = int(k)
    if not (0 <= k_int <= n):
        raise ValueError(f"k={k_int} out of bounds for n={n}")
    if k_int == 0:
        mask = np.zeros(n, dtype=bool)
    elif k_int == n:
        mask = np.ones(n, dtype=bool)
    else:
        mask = rank_priorities(scores_f64, track_ids) < k_int
    if int(mask.sum()) != k_int:
        raise AssertionError(f"Expected {k_int} selected tracks, got {int(mask.sum())}")
    return mask


def router_scores_frame0(df: pd.DataFrame, fusion_mode: str = PRIMARY_FUSION) -> dict[str, np.ndarray]:
    """Extract Frame-0-only router scores (higher score = higher priority to defer)."""
    if "confidence_score" in df.columns:
        conf_score = df["confidence_score"].to_numpy(dtype=np.float64)
    else:
        conf_score = -df["max_prob"].to_numpy(dtype=np.float64)

    if "margin_score" in df.columns:
        margin_score = df["margin_score"].to_numpy(dtype=np.float64)
    else:
        margin_score = -df["margin"].to_numpy(dtype=np.float64)

    ridge_col = f"g0_{fusion_mode}"
    if ridge_col in df.columns:
        ridge_score = df[ridge_col].to_numpy(dtype=np.float64)
    elif "ridge_score" in df.columns:
        ridge_score = df["ridge_score"].to_numpy(dtype=np.float64)
    else:
        ridge_score = df["g0"].to_numpy(dtype=np.float64)

    return {
        "confidence": conf_score,
        "margin": margin_score,
        "ridge_basic": ridge_score,
    }


def evaluate_fixed_budget_block(
    block: pd.DataFrame,
    k: int,
    fusion_mode: str = PRIMARY_FUSION,
    budget: float | None = None,
) -> list[dict]:
    """Evaluate Random (expected), Confidence, Margin, Ridge, and Oracle at exact k."""
    if block["track_id"].duplicated().any():
        raise ValueError("Duplicate track_id values within fixed-budget block")

    n = len(block)
    if n == 0:
        raise ValueError("Cannot evaluate fixed-budget block with 0 tracks")
    k_int = int(k)
    if not (0 <= k_int <= n):
        raise ValueError(f"k={k_int} out of bounds for block size {n}")

    ids = block["track_id"].to_numpy()
    y = block["class_id"].to_numpy(dtype=np.int64)
    p0 = block["p0"].to_numpy(dtype=np.int64)
    pf_col = f"pf_{fusion_mode}" if f"pf_{fusion_mode}" in block.columns else "pf"
    pf = block[pf_col].to_numpy(dtype=np.int64)

    p0_correct = (p0 == y).astype(np.int64)
    pf_correct = (pf == y).astype(np.int64)
    gain = pf_correct - p0_correct
    f0_acc = float(p0_correct.mean())
    ab_acc = float(pf_correct.mean())

    seed = int(block["seed"].iloc[0]) if "seed" in block.columns else 0
    condition = str(block["condition"].iloc[0]) if "condition" in block.columns else "unknown"
    eff_budget = float(k_int / n) if budget is None else float(budget)

    scores = router_scores_frame0(block, fusion_mode=fusion_mode)

    def _make_record(router_key: str, defers: float, fixed: float, intro: float, acc: float) -> dict:
        net = float(fixed - intro)
        return {
            "seed": seed,
            "condition": condition,
            "router": router_key,
            "label": TABLE1_LABELS[router_key],
            "fusion_mode": str(fusion_mode),
            "budget": eff_budget,
            "k": k_int,
            "n_tracks": n,
            "defers": float(defers),
            "defer_rate": float(defers / n),
            "accuracy": float(acc),
            "f0_accuracy": f0_acc,
            "always_both_accuracy": ab_acc,
            "fixed_errors": float(fixed),
            "introduced_errors": float(intro),
            "net_correct_gain": net,
            "net_gain_pp": float(100.0 * (acc - f0_acc)),
        }

    records = []
    prob = float(k_int) / float(n)
    rand_fixed = prob * float(np.sum(gain == 1))
    rand_intro = prob * float(np.sum(gain == -1))
    rand_acc = f0_acc + prob * (ab_acc - f0_acc)
    records.append(_make_record("random_expected", float(k_int), rand_fixed, rand_intro, rand_acc))

    for r_key in PRIMARY_ROUTERS:
        mask = select_topk_mask(scores[r_key], ids, k_int)
        fixed = float(np.sum(mask & (gain == 1)))
        intro = float(np.sum(mask & (gain == -1)))
        acc = f0_acc + (fixed - intro) / float(n)
        records.append(_make_record(r_key, float(mask.sum()), fixed, intro, acc))

    oracle_mask = select_topk_mask(gain.astype(np.float64), ids, k_int)
    oracle_fixed = float(np.sum(oracle_mask & (gain == 1)))
    oracle_intro = float(np.sum(oracle_mask & (gain == -1)))
    oracle_acc = f0_acc + (oracle_fixed - oracle_intro) / float(n)
    records.append(_make_record("oracle", float(oracle_mask.sum()), oracle_fixed, oracle_intro, oracle_acc))
    return records


def evaluate_fixed_budget(
    eval_df: pd.DataFrame,
    budgets=(PRIMARY_BUDGET,),
    fusion_mode: str = PRIMARY_FUSION,
) -> pd.DataFrame:
    """Run fixed-budget top-k evaluation per (seed, condition) across all requested budgets."""
    if eval_df.empty:
        return pd.DataFrame()
    work = eval_df.copy()
    if "seed" not in work.columns:
        work["seed"] = 0
    if "condition" not in work.columns:
        work["condition"] = "clean_clean"

    rows = []
    for (_, _), block in work.groupby(["seed", "condition"], sort=True):
        n = len(block)
        for b in budgets:
            k = budget_k(n, float(b))
            rows.extend(evaluate_fixed_budget_block(block, k=k, fusion_mode=fusion_mode, budget=float(b)))
    return pd.DataFrame(rows)


def verify_fixed_budget_invariants(
    eval_df: pd.DataFrame,
    budget: float = PRIMARY_BUDGET,
    fusion_mode: str = PRIMARY_FUSION,
    rng_seed: int = 17,
) -> dict:
    """Verify exact k, k=0/k=N boundary identities, gain accounting, and label/F15 invariance."""
    work = eval_df.copy()
    if "seed" not in work.columns:
        work["seed"] = 0
    if "condition" not in work.columns:
        work["condition"] = "clean_clean"

    rng = np.random.default_rng(rng_seed)
    pf_col = f"pf_{fusion_mode}" if f"pf_{fusion_mode}" in work.columns else "pf"
    gain_col = f"gain_{fusion_mode}" if f"gain_{fusion_mode}" in work.columns else "gain"

    blocks_checked = 0
    k_values = set()
    for (seed, cond), block in work.groupby(["seed", "condition"], sort=True):
        blocks_checked += 1
        n = len(block)
        k = budget_k(n, budget)
        k_values.add(k)
        ids = block["track_id"].to_numpy()
        scores_orig = router_scores_frame0(block, fusion_mode=fusion_mode)

        # 1 & 4. Exact k and net_correct_gain accounting at target k.
        rows_k = evaluate_fixed_budget_block(block, k=k, fusion_mode=fusion_mode, budget=budget)
        for rec in rows_k:
            if not np.isclose(rec["defers"], float(k), atol=1e-12):
                raise AssertionError(f"Budget mismatch for {seed}/{cond}/{rec['router']}: {rec['defers']} != {k}")
            expected_net = rec["fixed_errors"] - rec["introduced_errors"]
            if not np.isclose(rec["net_correct_gain"], expected_net, atol=1e-12):
                raise AssertionError(f"Net gain mismatch for {seed}/{cond}/{rec['router']}")
            expected_acc = rec["f0_accuracy"] + expected_net / float(n)
            if not np.isclose(rec["accuracy"], expected_acc, atol=1e-12):
                raise AssertionError(f"Accuracy identity mismatch for {seed}/{cond}/{rec['router']}")

        # 2. k=0 matches Frame-0 exactly.
        for rec in evaluate_fixed_budget_block(block, k=0, fusion_mode=fusion_mode, budget=0.0):
            if not np.isclose(rec["accuracy"], rec["f0_accuracy"], atol=1e-12):
                raise AssertionError(f"k=0 boundary mismatch for {seed}/{cond}/{rec['router']}")

        # 3. k=N matches Always Both exactly.
        for rec in evaluate_fixed_budget_block(block, k=n, fusion_mode=fusion_mode, budget=1.0):
            if not np.isclose(rec["accuracy"], rec["always_both_accuracy"], atol=1e-12):
                raise AssertionError(f"k=N boundary mismatch for {seed}/{cond}/{rec['router']}")

        # 5. Shuffling eval labels / F15 / fusion predictions must not alter router masks.
        perm = rng.permutation(n)
        shuffled = block.copy()
        shuffled["class_id"] = block["class_id"].to_numpy()[perm]
        if "p15" in shuffled.columns:
            shuffled["p15"] = block["p15"].to_numpy()[perm]
        if pf_col in shuffled.columns:
            shuffled[pf_col] = block[pf_col].to_numpy()[perm]
        if gain_col in shuffled.columns:
            shuffled[gain_col] = block[gain_col].to_numpy()[perm]
        scores_shuf = router_scores_frame0(shuffled, fusion_mode=fusion_mode)
        for r_key in PRIMARY_ROUTERS:
            m_orig = select_topk_mask(scores_orig[r_key], ids, k)
            m_shuf = select_topk_mask(scores_shuf[r_key], ids, k)
            if not np.array_equal(m_orig, m_shuf):
                raise AssertionError(f"Label/F15 leakage detected in {r_key} selection for {seed}/{cond}")

    return {
        "blocks_checked": blocks_checked,
        "k_values": sorted(k_values),
        "all_passed": True,
    }


def verify_sandbox_csv(sandbox_csv_path) -> pd.DataFrame | None:
    """Load GTSRB_benchmark_sandbox.csv if present for cross-check, tagged clearly as quota-adjusted."""
    path = Path(sandbox_csv_path)
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df["method_label"] = "quota điều chỉnh ngẫu nhiên"
    return df
