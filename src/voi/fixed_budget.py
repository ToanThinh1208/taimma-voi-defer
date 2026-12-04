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


def rank_priorities(scores, track_ids, tie_keys=None) -> np.ndarray:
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
    if tie_keys is not None:
        tk_arr = np.asarray([str(t) for t in tie_keys], dtype=str)
        if len(tk_arr) != n:
            raise ValueError("tie_keys must have the same length as scores")
        order = np.lexsort((np.arange(n, dtype=np.int64), tk_arr, -scores_f64))
    else:
        tie_hashes = tie_hash_u64(ids_arr)
        order = np.lexsort((np.arange(n, dtype=np.int64), tie_hashes, -scores_f64))
    prio = np.empty(n, dtype=np.int64)
    prio[order] = np.arange(n, dtype=np.int64)
    return prio


def select_topk_mask(scores, track_ids, k: int, tie_keys=None) -> np.ndarray:
    """Select exact top-k tracks using Frame-0 score and deterministic tie-break."""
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
        mask = rank_priorities(scores_f64, track_ids, tie_keys=tie_keys) < k_int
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


def proposal_router_scores(df: pd.DataFrame, router_keys=None) -> dict[str, np.ndarray]:
    """Extract Frame-0 priority scores for proposal routers (higher = higher priority to defer)."""
    from .routers import PROPOSAL_ALL_ROUTERS

    keys = tuple(router_keys) if router_keys is not None else PROPOSAL_ALL_ROUTERS
    out: dict[str, np.ndarray] = {}
    for key in keys:
        col = f"score_{key}"
        if col in df.columns:
            out[key] = df[col].to_numpy(dtype=np.float64)
        elif key == "confidence":
            out[key] = (
                df["confidence_score"].to_numpy(dtype=np.float64)
                if "confidence_score" in df.columns
                else -df["max_prob"].to_numpy(dtype=np.float64)
            )
        elif key == "margin":
            out[key] = (
                df["margin_score"].to_numpy(dtype=np.float64)
                if "margin_score" in df.columns
                else -df["margin"].to_numpy(dtype=np.float64)
            )
        elif key == "max_logit_norm":
            out[key] = df["max_logit_norm"].to_numpy(dtype=np.float64)
        elif key == "g0":
            c = "g0_mean" if "g0_mean" in df.columns else ("ridge_score" if "ridge_score" in df.columns else "g0")
            out[key] = df[c].to_numpy(dtype=np.float64)
        elif key == "g1_roi":
            c = "g1_roi_mean" if "g1_roi_mean" in df.columns else "g1_roi"
            out[key] = df[c].to_numpy(dtype=np.float64)
        else:
            raise KeyError(f"Missing Frame-0 score column {col!r} for router {key!r}")
    return out


def _tie_keys_from_df(df: pd.DataFrame) -> np.ndarray | None:
    if "tie_break_key" in df.columns:
        return df["tie_break_key"].astype(str).to_numpy()
    return None


def evaluate_proposal_fixed_budget(
    oof_df: pd.DataFrame,
    budgets=(PRIMARY_BUDGET,),
    router_keys=None,
    group_col: str = "fold",
) -> pd.DataFrame:
    """Evaluate Random (expected), proposal routers, and Oracle per (group_col, condition, budget)."""
    from .routers import PROPOSAL_ALL_ROUTERS, PROPOSAL_DISPLAY_LABELS

    if oof_df.empty:
        return pd.DataFrame()
    work = oof_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0
    if "condition" not in work.columns:
        work["condition"] = "clean_clean"
    keys = tuple(router_keys) if router_keys is not None else PROPOSAL_ALL_ROUTERS

    rows = []
    for (grp_val, cond), block in work.groupby([group_col, "condition"], sort=True):
        if block["track_id"].duplicated().any():
            raise ValueError(f"Duplicate track_id within ({group_col}={grp_val}, condition={cond})")
        n = len(block)
        ids = block["track_id"].to_numpy()
        tie_keys = _tie_keys_from_df(block)
        y = block["class_id"].to_numpy(dtype=np.int64)
        p0 = block["p0"].to_numpy(dtype=np.int64)
        pf = block["pf"].to_numpy(dtype=np.int64)
        p0_ok = (p0 == y).astype(np.int64)
        pf_ok = (pf == y).astype(np.int64)
        gain = pf_ok - p0_ok
        f0_acc = float(p0_ok.mean())
        ab_acc = float(pf_ok.mean())
        scores = proposal_router_scores(block, router_keys=keys)

        for b in budgets:
            b_val = float(b)
            k_int = budget_k(n, b_val)

            def _rec(r_key: str, defers: float, fixed: float, intro: float, acc: float) -> dict:
                net = float(fixed - intro)
                return {
                    group_col: int(grp_val),
                    "condition": str(cond),
                    "router": r_key,
                    "label": PROPOSAL_DISPLAY_LABELS.get(r_key, r_key),
                    "budget": b_val,
                    "k": int(k_int),
                    "n_tracks": int(n),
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

            prob = float(k_int) / float(n)
            rand_fixed = prob * float(np.sum(gain == 1))
            rand_intro = prob * float(np.sum(gain == -1))
            rand_acc = f0_acc + prob * (ab_acc - f0_acc)
            rows.append(_rec("random_expected", float(k_int), rand_fixed, rand_intro, rand_acc))

            for r_key in keys:
                mask = select_topk_mask(scores[r_key], ids, k_int, tie_keys=tie_keys)
                fixed = float(np.sum(mask & (gain == 1)))
                intro = float(np.sum(mask & (gain == -1)))
                acc = f0_acc + (fixed - intro) / float(n)
                rows.append(_rec(r_key, float(mask.sum()), fixed, intro, acc))

            oracle_mask = select_topk_mask(gain.astype(np.float64), ids, k_int, tie_keys=tie_keys)
            o_fixed = float(np.sum(oracle_mask & (gain == 1)))
            o_intro = float(np.sum(oracle_mask & (gain == -1)))
            o_acc = f0_acc + (o_fixed - o_intro) / float(n)
            rows.append(_rec("oracle", float(oracle_mask.sum()), o_fixed, o_intro, o_acc))

    return pd.DataFrame(rows)


def compare_router_pair_fixed_budget(
    oof_df: pd.DataFrame,
    router_a: str,
    router_b: str,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> dict:
    """Compare exact top-k selections of router_a vs router_b pooled across folds by track count."""
    sub = oof_df[oof_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        raise ValueError(f"No rows for condition={condition!r}")
    if group_col not in sub.columns:
        sub[group_col] = 0

    total_n = 0
    total_k = 0
    total_correct_a = 0
    total_correct_b = 0
    n_only_a = 0
    n_only_b = 0
    n_both = 0
    only_a_fixed = 0
    only_a_intro = 0
    only_b_fixed = 0
    only_b_intro = 0
    sum_g_only_a = 0
    sum_g_only_b = 0
    n_only_a_correct = 0
    n_only_b_correct = 0
    per_fold = []

    for grp_val, block in sub.groupby(group_col, sort=True):
        n = len(block)
        k_int = budget_k(n, float(budget))
        ids = block["track_id"].to_numpy()
        tie_keys = _tie_keys_from_df(block)
        y = block["class_id"].to_numpy(dtype=np.int64)
        p0 = block["p0"].to_numpy(dtype=np.int64)
        pf = block["pf"].to_numpy(dtype=np.int64)
        p0_ok = (p0 == y).astype(np.int64)
        pf_ok = (pf == y).astype(np.int64)
        gain = pf_ok - p0_ok

        scores = proposal_router_scores(block, router_keys=(router_a, router_b))
        m_a = select_topk_mask(scores[router_a], ids, k_int, tie_keys=tie_keys)
        m_b = select_topk_mask(scores[router_b], ids, k_int, tie_keys=tie_keys)

        only_a = m_a & (~m_b)
        only_b = m_b & (~m_a)
        if int(only_a.sum()) != int(only_b.sum()):
            raise AssertionError(
                f"Expected |only_A| == |only_B| in {group_col}={grp_val}: {int(only_a.sum())} != {int(only_b.sum())}"
            )

        c_a = np.where(m_a, pf_ok, p0_ok).astype(bool)
        c_b = np.where(m_b, pf_ok, p0_ok).astype(bool)
        fold_only_a_ok = int(np.sum(c_a & (~c_b)))
        fold_only_b_ok = int(np.sum((~c_a) & c_b))
        n_only_a_correct += fold_only_a_ok
        n_only_b_correct += fold_only_b_ok

        diff_fold_acc = float(c_a.mean() - c_b.mean())
        expected_fold_diff = float((gain[only_a].sum() - gain[only_b].sum()) / float(n))
        if abs(diff_fold_acc - expected_fold_diff) > 1e-12:
            raise AssertionError("Accuracy diff != (sum g_onlyA - sum g_onlyB) / N")

        total_n += n
        total_k += k_int
        total_correct_a += int(c_a.sum())
        total_correct_b += int(c_b.sum())
        n_only_a += int(only_a.sum())
        n_only_b += int(only_b.sum())
        n_both += int((m_a & m_b).sum())
        only_a_fixed += int(np.sum(only_a & (gain == 1)))
        only_a_intro += int(np.sum(only_a & (gain == -1)))
        only_b_fixed += int(np.sum(only_b & (gain == 1)))
        only_b_intro += int(np.sum(only_b & (gain == -1)))
        sum_g_only_a += int(gain[only_a].sum())
        sum_g_only_b += int(gain[only_b].sum())

        per_fold.append({
            group_col: int(grp_val),
            "n_tracks": int(n),
            "k": int(k_int),
            "both_selected": int((m_a & m_b).sum()),
            "only_a": int(only_a.sum()),
            "only_b": int(only_b.sum()),
            "only_a_fixed": int(np.sum(only_a & (gain == 1))),
            "only_a_introduced": int(np.sum(only_a & (gain == -1))),
            "only_b_fixed": int(np.sum(only_b & (gain == 1))),
            "only_b_introduced": int(np.sum(only_b & (gain == -1))),
            "n_only_a_correct": fold_only_a_ok,
            "n_only_b_correct": fold_only_b_ok,
            "diff_pp": float(100.0 * diff_fold_acc),
        })

    acc_a = total_correct_a / float(total_n)
    acc_b = total_correct_b / float(total_n)
    expected_diff = (sum_g_only_a - sum_g_only_b) / float(total_n)
    if abs((acc_a - acc_b) - expected_diff) > 1e-12:
        raise AssertionError("Pooled accuracy diff != (sum g_onlyA - sum g_onlyB) / N")
    n_disagree_corr = int(n_only_a_correct + n_only_b_correct)

    return {
        "condition": str(condition),
        "budget": float(budget),
        "router_a": str(router_a),
        "router_b": str(router_b),
        "n_tracks": int(total_n),
        "k_total": int(total_k),
        "acc_a": float(acc_a),
        "acc_b": float(acc_b),
        "diff_pp": float(100.0 * (acc_a - acc_b)),
        "only_a_selected": int(n_only_a),
        "only_b_selected": int(n_only_b),
        "both_selected": int(n_both),
        "only_a_fixed": int(only_a_fixed),
        "only_a_introduced": int(only_a_intro),
        "only_b_fixed": int(only_b_fixed),
        "only_b_introduced": int(only_b_intro),
        "sum_g_only_a": int(sum_g_only_a),
        "sum_g_only_b": int(sum_g_only_b),
        "n_only_a_correct": int(n_only_a_correct),
        "n_only_b_correct": int(n_only_b_correct),
        "n_disagree_correctness": n_disagree_corr,
        "p_disagree_correctness": float(n_disagree_corr / float(total_n)),
        "per_fold": per_fold,
    }


def _clean_int_or_float(val: float):
    fval = float(val)
    if abs(fval - round(fval)) <= 1e-9:
        return int(round(fval))
    return fval


def build_rq1_fold_contrasts(
    fixed_clean_df: pd.DataFrame,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> pd.DataFrame:
    """Build per-fold and pooled net-gain contrasts for Margin, Confidence, g0, and g1_roi."""
    if fixed_clean_df.empty:
        raise ValueError("fixed_clean_df is empty")
    sub = fixed_clean_df.copy()
    if "condition" in sub.columns:
        sub = sub[sub["condition"].astype(str) == str(condition)]
    if "budget" in sub.columns:
        sub = sub[np.isclose(sub["budget"].astype(float), float(budget), atol=1e-9)]
    if sub.empty:
        raise ValueError(f"No rows in fixed_clean_df for condition={condition!r}, budget={budget}")
    if group_col not in sub.columns:
        raise ValueError(f"Missing group_col={group_col!r} in fixed_clean_df")

    req_routers = ("margin", "confidence", "g0", "g1_roi")
    rows = []
    acc_correct_sum = {r: 0.0 for r in req_routers}
    net_sum = {r: 0.0 for r in req_routers}
    total_n = 0
    total_k = 0

    for grp_val, grp_df in sub.groupby(group_col, sort=True):
        present = set(grp_df["router"].astype(str))
        missing = [r for r in req_routers if r not in present]
        if missing:
            raise ValueError(f"Missing routers {missing} in {group_col}={grp_val}")

        by_r = {}
        for r in req_routers:
            r_rows = grp_df[grp_df["router"].astype(str) == r]
            if len(r_rows) != 1:
                raise ValueError(f"Expected 1 row for router={r!r} in {group_col}={grp_val}, got {len(r_rows)}")
            by_r[r] = r_rows.iloc[0]

        n_vals = {int(by_r[r]["n_tracks"]) for r in req_routers}
        k_vals = {int(by_r[r]["k"]) for r in req_routers}
        if len(n_vals) != 1 or len(k_vals) != 1:
            raise AssertionError(f"Inconsistent n_tracks or k across routers in {group_col}={grp_val}: n={n_vals}, k={k_vals}")

        n_tracks = next(iter(n_vals))
        k_int = next(iter(k_vals))
        total_n += n_tracks
        total_k += k_int

        nets = {r: float(by_r[r]["net_correct_gain"]) for r in req_routers}
        accs = {r: float(by_r[r]["accuracy"]) for r in req_routers}
        for r in req_routers:
            net_sum[r] += nets[r]
            acc_correct_sum[r] += accs[r] * float(n_tracks)

        roi_minus_margin = nets["g1_roi"] - nets["margin"]
        roi_minus_g0 = nets["g1_roi"] - nets["g0"]
        rows.append({
            group_col: str(int(grp_val)) if isinstance(grp_val, (int, np.integer)) else str(grp_val),
            "n_tracks": int(n_tracks),
            "k": int(k_int),
            "margin_net_gain": _clean_int_or_float(nets["margin"]),
            "confidence_net_gain": _clean_int_or_float(nets["confidence"]),
            "g0_net_gain": _clean_int_or_float(nets["g0"]),
            "g1_roi_net_gain": _clean_int_or_float(nets["g1_roi"]),
            "roi_minus_margin_net_gain": _clean_int_or_float(roi_minus_margin),
            "roi_minus_g0_net_gain": _clean_int_or_float(roi_minus_g0),
            "margin_acc_pct": 100.0 * accs["margin"],
            "confidence_acc_pct": 100.0 * accs["confidence"],
            "g0_acc_pct": 100.0 * accs["g0"],
            "g1_roi_acc_pct": 100.0 * accs["g1_roi"],
            "roi_minus_margin_pp": 100.0 * roi_minus_margin / float(n_tracks),
            "roi_minus_g0_pp": 100.0 * roi_minus_g0 / float(n_tracks),
        })

    pool_roi_minus_margin = net_sum["g1_roi"] - net_sum["margin"]
    pool_roi_minus_g0 = net_sum["g1_roi"] - net_sum["g0"]
    rows.append({
        group_col: "pooled",
        "n_tracks": int(total_n),
        "k": int(total_k),
        "margin_net_gain": _clean_int_or_float(net_sum["margin"]),
        "confidence_net_gain": _clean_int_or_float(net_sum["confidence"]),
        "g0_net_gain": _clean_int_or_float(net_sum["g0"]),
        "g1_roi_net_gain": _clean_int_or_float(net_sum["g1_roi"]),
        "roi_minus_margin_net_gain": _clean_int_or_float(pool_roi_minus_margin),
        "roi_minus_g0_net_gain": _clean_int_or_float(pool_roi_minus_g0),
        "margin_acc_pct": 100.0 * acc_correct_sum["margin"] / float(total_n),
        "confidence_acc_pct": 100.0 * acc_correct_sum["confidence"] / float(total_n),
        "g0_acc_pct": 100.0 * acc_correct_sum["g0"] / float(total_n),
        "g1_roi_acc_pct": 100.0 * acc_correct_sum["g1_roi"] / float(total_n),
        "roi_minus_margin_pp": 100.0 * pool_roi_minus_margin / float(total_n),
        "roi_minus_g0_pp": 100.0 * pool_roi_minus_g0 / float(total_n),
    })

    cols = [
        group_col,
        "n_tracks",
        "k",
        "margin_net_gain",
        "confidence_net_gain",
        "g0_net_gain",
        "g1_roi_net_gain",
        "roi_minus_margin_net_gain",
        "roi_minus_g0_net_gain",
        "margin_acc_pct",
        "confidence_acc_pct",
        "g0_acc_pct",
        "g1_roi_acc_pct",
        "roi_minus_margin_pp",
        "roi_minus_g0_pp",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_router_pair_overlap_table(pair_result: dict, group_col: str = "fold") -> pd.DataFrame:
    """Build per-fold and pooled overlap/exclusive-outcome table from compare_router_pair_fixed_budget()."""
    router_a = str(pair_result["router_a"])
    router_b = str(pair_result["router_b"])
    per_fold = pair_result.get("per_fold") or []
    if not per_fold:
        raise ValueError("pair_result['per_fold'] is empty")

    rows = []
    for pf in per_fold:
        k_val = int(pf["k"])
        only_a = int(pf["only_a"])
        only_b = int(pf["only_b"])
        both_selected = int(pf.get("both_selected", k_val - only_a))
        if only_a != only_b:
            raise AssertionError(f"Expected only_a == only_b in {group_col}={pf.get(group_col)}: {only_a} != {only_b}")
        if both_selected < 0 or both_selected + only_a != k_val:
            raise AssertionError(f"Invalid overlap partition in {group_col}={pf.get(group_col)}: both={both_selected}, only_a={only_a}, k={k_val}")

        a_fixed = int(pf["only_a_fixed"])
        a_intro = int(pf["only_a_introduced"])
        b_fixed = int(pf["only_b_fixed"])
        b_intro = int(pf["only_b_introduced"])
        a_net = a_fixed - a_intro
        b_net = b_fixed - b_intro
        grp_raw = pf[group_col]
        rows.append({
            group_col: str(int(grp_raw)) if isinstance(grp_raw, (int, np.integer)) else str(grp_raw),
            "router_a": router_a,
            "router_b": router_b,
            "n_tracks": int(pf["n_tracks"]),
            "k": k_val,
            "both_selected": both_selected,
            "only_a_selected": only_a,
            "only_b_selected": only_b,
            "only_a_fixed": a_fixed,
            "only_a_introduced": a_intro,
            "only_a_net_gain": a_net,
            "only_b_fixed": b_fixed,
            "only_b_introduced": b_intro,
            "only_b_net_gain": b_net,
            "net_gain_diff": a_net - b_net,
            "diff_pp": float(pf["diff_pp"]),
        })

    pool_k = int(pair_result["k_total"])
    pool_both = int(pair_result["both_selected"])
    pool_only_a = int(pair_result["only_a_selected"])
    pool_only_b = int(pair_result["only_b_selected"])
    pool_a_fixed = int(pair_result["only_a_fixed"])
    pool_a_intro = int(pair_result["only_a_introduced"])
    pool_b_fixed = int(pair_result["only_b_fixed"])
    pool_b_intro = int(pair_result["only_b_introduced"])
    pool_a_net = pool_a_fixed - pool_a_intro
    pool_b_net = pool_b_fixed - pool_b_intro

    if pool_only_a != pool_only_b:
        raise AssertionError(f"Pooled only_a_selected != only_b_selected: {pool_only_a} != {pool_only_b}")
    if pool_both + pool_only_a != pool_k:
        raise AssertionError(f"Pooled both_selected + only_a_selected != k: {pool_both} + {pool_only_a} != {pool_k}")
    if pool_a_net != int(pair_result["sum_g_only_a"]) or pool_b_net != int(pair_result["sum_g_only_b"]):
        raise AssertionError("Pooled exclusive net gain does not match sum_g_only_a / sum_g_only_b")

    pooled_row = {
        group_col: "pooled",
        "router_a": router_a,
        "router_b": router_b,
        "n_tracks": int(pair_result["n_tracks"]),
        "k": pool_k,
        "both_selected": pool_both,
        "only_a_selected": pool_only_a,
        "only_b_selected": pool_only_b,
        "only_a_fixed": pool_a_fixed,
        "only_a_introduced": pool_a_intro,
        "only_a_net_gain": pool_a_net,
        "only_b_fixed": pool_b_fixed,
        "only_b_introduced": pool_b_intro,
        "only_b_net_gain": pool_b_net,
        "net_gain_diff": pool_a_net - pool_b_net,
        "diff_pp": float(pair_result["diff_pp"]),
    }

    count_cols = (
        "n_tracks",
        "k",
        "both_selected",
        "only_a_selected",
        "only_b_selected",
        "only_a_fixed",
        "only_a_introduced",
        "only_a_net_gain",
        "only_b_fixed",
        "only_b_introduced",
        "only_b_net_gain",
        "net_gain_diff",
    )
    for col in count_cols:
        fold_sum = sum(int(r[col]) for r in rows)
        if fold_sum != int(pooled_row[col]):
            raise AssertionError(f"Per-fold sum mismatch for {col}: {fold_sum} != {pooled_row[col]}")

    rows.append(pooled_row)
    cols = [
        group_col,
        "router_a",
        "router_b",
        "n_tracks",
        "k",
        "both_selected",
        "only_a_selected",
        "only_b_selected",
        "only_a_fixed",
        "only_a_introduced",
        "only_a_net_gain",
        "only_b_fixed",
        "only_b_introduced",
        "only_b_net_gain",
        "net_gain_diff",
        "diff_pp",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_budget_sensitivity_contrasts(
    sens_df: pd.DataFrame,
    budgets=(0.05, 0.10, 0.25),
    primary_budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> pd.DataFrame:
    """Summarize pooled ROI - Margin and ROI - g0 contrasts across sensitivity quotas."""
    if sens_df.empty:
        raise ValueError("sens_df is empty")
    if "budget" not in sens_df.columns:
        raise ValueError("Missing 'budget' column in sens_df")

    available_budgets = sens_df["budget"].astype(float).to_numpy()
    out_rows = []
    for b in budgets:
        b_val = float(b)
        if not np.any(np.isclose(available_budgets, b_val, atol=1e-9)):
            continue
        fc_df = build_rq1_fold_contrasts(
            sens_df,
            budget=b_val,
            condition=condition,
            group_col=group_col,
        )
        pooled = fc_df[fc_df[group_col] == "pooled"].iloc[0].to_dict()
        pooled.pop(group_col, None)
        out_rows.append({
            "budget": b_val,
            "budget_pct": int(round(100.0 * b_val)),
            "role": "primary_locked" if np.isclose(b_val, float(primary_budget), atol=1e-9) else "sensitivity",
            **pooled,
        })

    if not out_rows:
        raise ValueError(f"None of requested budgets {budgets} found in sens_df")

    cols = [
        "budget",
        "budget_pct",
        "role",
        "n_tracks",
        "k",
        "margin_net_gain",
        "confidence_net_gain",
        "g0_net_gain",
        "g1_roi_net_gain",
        "roi_minus_margin_net_gain",
        "roi_minus_g0_net_gain",
        "margin_acc_pct",
        "confidence_acc_pct",
        "g0_acc_pct",
        "g1_roi_acc_pct",
        "roi_minus_margin_pp",
        "roi_minus_g0_pp",
    ]
    return pd.DataFrame(out_rows, columns=cols)


def evaluate_rq2_dual_oracle(
    oof_df: pd.DataFrame,
    condition_pairs=(("clean_clean", "clean_blur"), ("blur_clean", "blur_blur")),
    router_keys=("confidence", "margin", "g0", "g1_roi"),
    budget: float = PRIMARY_BUDGET,
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate RQ2 Shared-F0 vs Separate Oracle bounds on F0-matched condition pairs."""
    work = oof_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0

    by_fold_rows = []
    pooled_rows = []

    for cond_a, cond_b in condition_pairs:
        pair_label = f"{cond_a} <-> {cond_b}"
        fold_groups = sorted(work[group_col].unique())
        accum_n = 0
        accum_k = 0
        accum_sep_correct_a = 0
        accum_sep_correct_b = 0
        accum_shr_correct_a = 0
        accum_shr_correct_b = 0
        accum_sep_fixed_a = 0
        accum_sep_intro_a = 0
        accum_sep_fixed_b = 0
        accum_sep_intro_b = 0
        accum_shr_fixed_a = 0
        accum_shr_intro_a = 0
        accum_shr_fixed_b = 0
        accum_shr_intro_b = 0
        accum_sep_overlap = 0
        accum_sep_union = 0
        accum_r_correct_a = {r: 0 for r in router_keys}
        accum_r_correct_b = {r: 0 for r in router_keys}
        accum_r_shr_overlap = {r: 0 for r in router_keys}
        accum_r_shr_union = {r: 0 for r in router_keys}

        for grp_val in fold_groups:
            blk_a = work[(work[group_col] == grp_val) & (work["condition"] == cond_a)].sort_values("track_id").reset_index(drop=True)
            blk_b = work[(work[group_col] == grp_val) & (work["condition"] == cond_b)].sort_values("track_id").reset_index(drop=True)
            if blk_a.empty or blk_b.empty:
                raise ValueError(f"Missing condition rows in {group_col}={grp_val} for pair {pair_label}")
            if not np.array_equal(blk_a["track_id"].to_numpy(), blk_b["track_id"].to_numpy()):
                raise ValueError(f"Mismatched track_ids in {group_col}={grp_val} for pair {pair_label}")

            # Verify identical Frame-0 logits/predictions/scores across F0-matched conditions.
            for col in ("p0", "max_prob", "margin", "norm_entropy"):
                if col in blk_a.columns and col in blk_b.columns:
                    if not np.allclose(blk_a[col].to_numpy(dtype=np.float64), blk_b[col].to_numpy(dtype=np.float64), atol=1e-9):
                        raise AssertionError(f"Frame-0 mismatch in {col} between {cond_a} and {cond_b} (fold={grp_val})")

            scores_a = proposal_router_scores(blk_a, router_keys=router_keys)
            scores_b = proposal_router_scores(blk_b, router_keys=router_keys)
            for r_key in router_keys:
                if not np.allclose(scores_a[r_key], scores_b[r_key], atol=1e-9):
                    raise AssertionError(f"Frame-0 router score mismatch in {r_key} between {cond_a} and {cond_b}")

            n = len(blk_a)
            k_int = budget_k(n, float(budget))
            ids = blk_a["track_id"].to_numpy()
            tie_keys = _tie_keys_from_df(blk_a)
            y = blk_a["class_id"].to_numpy(dtype=np.int64)
            p0 = blk_a["p0"].to_numpy(dtype=np.int64)
            pf_a = blk_a["pf"].to_numpy(dtype=np.int64)
            pf_b = blk_b["pf"].to_numpy(dtype=np.int64)

            p0_ok = (p0 == y).astype(np.int64)
            pf_a_ok = (pf_a == y).astype(np.int64)
            pf_b_ok = (pf_b == y).astype(np.int64)
            g_a = pf_a_ok - p0_ok
            g_b = pf_b_ok - p0_ok
            g_avg = 0.5 * (g_a.astype(np.float64) + g_b.astype(np.float64))

            m_sep_a = select_topk_mask(g_a.astype(np.float64), ids, k_int, tie_keys=tie_keys)
            m_sep_b = select_topk_mask(g_b.astype(np.float64), ids, k_int, tie_keys=tie_keys)
            m_shared = select_topk_mask(g_avg, ids, k_int, tie_keys=tie_keys)

            c_sep_a = np.where(m_sep_a, pf_a_ok, p0_ok)
            c_sep_b = np.where(m_sep_b, pf_b_ok, p0_ok)
            c_shr_a = np.where(m_shared, pf_a_ok, p0_ok)
            c_shr_b = np.where(m_shared, pf_b_ok, p0_ok)

            acc_sep = 0.5 * (float(c_sep_a.mean()) + float(c_sep_b.mean()))
            acc_shr = 0.5 * (float(c_shr_a.mean()) + float(c_shr_b.mean()))
            if acc_sep < acc_shr - 1e-12:
                raise AssertionError(f"RQ2 invariant violated: oracle_separate ({acc_sep}) < oracle_shared ({acc_shr})")

            accum_n += n
            accum_k += k_int
            accum_sep_correct_a += int(c_sep_a.sum())
            accum_sep_correct_b += int(c_sep_b.sum())
            accum_shr_correct_a += int(c_shr_a.sum())
            accum_shr_correct_b += int(c_shr_b.sum())
            accum_sep_fixed_a += int(np.sum(m_sep_a & (g_a == 1)))
            accum_sep_intro_a += int(np.sum(m_sep_a & (g_a == -1)))
            accum_sep_fixed_b += int(np.sum(m_sep_b & (g_b == 1)))
            accum_sep_intro_b += int(np.sum(m_sep_b & (g_b == -1)))
            accum_shr_fixed_a += int(np.sum(m_shared & (g_a == 1)))
            accum_shr_intro_a += int(np.sum(m_shared & (g_a == -1)))
            accum_shr_fixed_b += int(np.sum(m_shared & (g_b == 1)))
            accum_shr_intro_b += int(np.sum(m_shared & (g_b == -1)))
            accum_sep_overlap += int(np.sum(m_sep_a & m_sep_b))
            accum_sep_union += int(np.sum(m_sep_a | m_sep_b))

            sep_jacc = float(np.sum(m_sep_a & m_sep_b) / max(1, np.sum(m_sep_a | m_sep_b)))
            for r_key in router_keys:
                m_r = select_topk_mask(scores_a[r_key], ids, k_int, tie_keys=tie_keys)
                c_r_a = np.where(m_r, pf_a_ok, p0_ok)
                c_r_b = np.where(m_r, pf_b_ok, p0_ok)
                acc_r = 0.5 * (float(c_r_a.mean()) + float(c_r_b.mean()))
                if acc_shr < acc_r - 1e-12:
                    raise AssertionError(
                        f"RQ2 invariant violated: oracle_shared ({acc_shr}) < {r_key} ({acc_r})"
                    )
                accum_r_correct_a[r_key] += int(c_r_a.sum())
                accum_r_correct_b[r_key] += int(c_r_b.sum())
                accum_r_shr_overlap[r_key] += int(np.sum(m_r & m_shared))
                accum_r_shr_union[r_key] += int(np.sum(m_r | m_shared))

                by_fold_rows.append({
                    group_col: int(grp_val),
                    "pair": pair_label,
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "router": r_key,
                    "n_tracks": int(n),
                    "k": int(k_int),
                    "acc_router_pct": 100.0 * acc_r,
                    "acc_oracle_shared_pct": 100.0 * acc_shr,
                    "acc_oracle_separate_pct": 100.0 * acc_sep,
                    "gap_router_to_shared_pp": 100.0 * (acc_shr - acc_r),
                    "gap_shared_to_separate_pp": 100.0 * (acc_sep - acc_shr),
                    "sep_ab_overlap": int(np.sum(m_sep_a & m_sep_b)),
                    "sep_ab_jaccard": sep_jacc,
                    "router_shared_overlap": int(np.sum(m_r & m_shared)),
                    "router_shared_jaccard": float(np.sum(m_r & m_shared) / max(1, np.sum(m_r | m_shared))),
                })

        acc_sep_pool = 0.5 * (accum_sep_correct_a + accum_sep_correct_b) / float(accum_n)
        acc_shr_pool = 0.5 * (accum_shr_correct_a + accum_shr_correct_b) / float(accum_n)
        sep_jacc_pool = float(accum_sep_overlap / max(1, accum_sep_union))
        for r_key in router_keys:
            acc_r_pool = 0.5 * (accum_r_correct_a[r_key] + accum_r_correct_b[r_key]) / float(accum_n)
            pooled_rows.append({
                "pair": pair_label,
                "cond_a": cond_a,
                "cond_b": cond_b,
                "router": r_key,
                "n_tracks": int(accum_n),
                "k_total": int(accum_k),
                "acc_router_pct": 100.0 * acc_r_pool,
                "acc_oracle_shared_pct": 100.0 * acc_shr_pool,
                "acc_oracle_separate_pct": 100.0 * acc_sep_pool,
                "gap_router_to_shared_pp": 100.0 * (acc_shr_pool - acc_r_pool),
                "gap_shared_to_separate_pp": 100.0 * (acc_sep_pool - acc_shr_pool),
                "total_gap_router_to_separate_pp": 100.0 * (acc_sep_pool - acc_r_pool),
                "sep_ab_overlap": int(accum_sep_overlap),
                "sep_ab_jaccard": sep_jacc_pool,
                "router_shared_overlap": int(accum_r_shr_overlap[r_key]),
                "router_shared_jaccard": float(accum_r_shr_overlap[r_key] / max(1, accum_r_shr_union[r_key])),
                "sep_fixed_a": int(accum_sep_fixed_a),
                "sep_introduced_a": int(accum_sep_intro_a),
                "sep_fixed_b": int(accum_sep_fixed_b),
                "sep_introduced_b": int(accum_sep_intro_b),
                "shared_fixed_a": int(accum_shr_fixed_a),
                "shared_introduced_a": int(accum_shr_intro_a),
                "shared_fixed_b": int(accum_shr_fixed_b),
                "shared_introduced_b": int(accum_shr_intro_b),
            })

    return pd.DataFrame(pooled_rows), pd.DataFrame(by_fold_rows)


def verify_proposal_invariants(
    oof_df: pd.DataFrame,
    router_keys,
    budget: float = PRIMARY_BUDGET,
    condition_pairs=None,
    group_col: str = "fold",
    rng_seed: int = 17,
) -> dict:
    """Verify exact k=0, k=N, |only_A|==|only_B|, gain identity, label/F15 invariance, and RQ2 bounds."""
    keys = tuple(router_keys)
    work = oof_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0
    if "condition" not in work.columns:
        work["condition"] = "clean_clean"

    rng = np.random.default_rng(rng_seed)
    blocks_checked = 0
    k_values = set()

    for (grp_val, cond), block in work.groupby([group_col, "condition"], sort=True):
        blocks_checked += 1
        n = len(block)
        k_int = budget_k(n, float(budget))
        k_values.add(k_int)
        ids = block["track_id"].to_numpy()
        tie_keys = _tie_keys_from_df(block)
        scores_orig = proposal_router_scores(block, router_keys=keys)

        for b_test, label_tag in [(float(budget), "target"), (0.0, "k=0"), (1.0, "k=N")]:
            k_test = budget_k(n, b_test)
            rows_k = evaluate_proposal_fixed_budget(block, budgets=(b_test,), router_keys=keys, group_col=group_col)
            for rec in rows_k.to_dict("records"):
                if not np.isclose(rec["defers"], float(k_test), atol=1e-12):
                    raise AssertionError(f"{label_tag} defer mismatch in {grp_val}/{cond}/{rec['router']}")
                if b_test == 0.0 and not np.isclose(rec["accuracy"], rec["f0_accuracy"], atol=1e-12):
                    raise AssertionError(f"k=0 mismatch in {grp_val}/{cond}/{rec['router']}")
                if b_test == 1.0 and not np.isclose(rec["accuracy"], rec["always_both_accuracy"], atol=1e-12):
                    raise AssertionError(f"k=N mismatch in {grp_val}/{cond}/{rec['router']}")

        # Permuting labels and Frame-15 predictions must leave Frame-0 scores and top-k masks invariant.
        perm = rng.permutation(n)
        shuffled = block.copy()
        shuffled["class_id"] = block["class_id"].to_numpy()[perm]
        for col in ("p15", "pf", "gain"):
            if col in shuffled.columns:
                shuffled[col] = block[col].to_numpy()[perm]
        scores_shuf = proposal_router_scores(shuffled, router_keys=keys)
        for r_key in keys:
            m_orig = select_topk_mask(scores_orig[r_key], ids, k_int, tie_keys=tie_keys)
            m_shuf = select_topk_mask(scores_shuf[r_key], ids, k_int, tie_keys=tie_keys)
            if not np.array_equal(m_orig, m_shuf):
                raise AssertionError(f"Label/F15 leakage in {r_key} for {grp_val}/{cond}")

    if "clean_clean" in set(work["condition"].astype(str)) and "g1_roi" in keys and "margin" in keys:
        compare_router_pair_fixed_budget(work, "g1_roi", "margin", budget=budget, condition="clean_clean", group_col=group_col)
        if "g0" in keys:
            compare_router_pair_fixed_budget(work, "g1_roi", "g0", budget=budget, condition="clean_clean", group_col=group_col)

    if condition_pairs:
        present = set(work["condition"].astype(str))
        valid_pairs = [(a, b) for a, b in condition_pairs if a in present and b in present]
        if valid_pairs:
            rq2_keys = tuple(r for r in ("confidence", "margin", "g0", "g1_roi") if r in keys)
            if rq2_keys:
                evaluate_rq2_dual_oracle(work, condition_pairs=valid_pairs, router_keys=rq2_keys, budget=budget, group_col=group_col)

    return {"blocks_checked": blocks_checked, "k_values": sorted(k_values), "all_passed": True}


def format_table5_overlap_display(ov_df: pd.DataFrame, group_col: str = "fold") -> pd.DataFrame:
    """Format Table 5 overlap counts with unambiguous Vietnamese labels and verify both + exclusive == k."""
    if ov_df.empty:
        return pd.DataFrame()
    rows = []
    for r in ov_df.itertuples(index=False):
        both_sel = int(r.both_selected)
        only_a = int(r.only_a_selected)
        only_b = int(r.only_b_selected)
        k_val = int(r.k)
        if only_a != only_b:
            raise AssertionError(f"Table 5 invariant failed: only_a_selected ({only_a}) != only_b_selected ({only_b})")
        if both_sel + only_a != k_val:
            raise AssertionError(f"Table 5 invariant failed: Cả hai chọn ({both_sel}) + Chỉ một bên chọn ({only_a}) != k ({k_val})")
        rows.append({
            group_col: str(getattr(r, group_col)),
            "router_a": str(r.router_a),
            "router_b": str(r.router_b),
            "N": int(r.n_tracks),
            "Tổng quota (k)": k_val,
            "Cả hai chọn": both_sel,
            "Chỉ một bên chọn (mỗi bên)": only_a,
            "Riêng A sửa sai": int(r.only_a_fixed),
            "Riêng A làm sai": int(r.only_a_introduced),
            "Riêng A ròng": int(r.only_a_net_gain),
            "Riêng B sửa sai": int(r.only_b_fixed),
            "Riêng B làm sai": int(r.only_b_introduced),
            "Riêng B ròng": int(r.only_b_net_gain),
            "Chênh ròng (A−B)": int(r.net_gain_diff),
            "Chênh (pp)": float(r.diff_pp),
        })
    return pd.DataFrame(rows)


def evaluate_multiseed_fixed_budget(
    oof_all_df: pd.DataFrame,
    budgets=(PRIMARY_BUDGET,),
    router_keys=None,
    group_col: str = "fold",
) -> pd.DataFrame:
    """Evaluate fixed-budget top-k per (seed, fold, condition, budget), verifying identical track alignment."""
    from .routers import PROPOSAL_ALL_ROUTERS

    if oof_all_df.empty:
        return pd.DataFrame()
    work = oof_all_df.copy()
    if "seed" not in work.columns:
        work["seed"] = 0
    keys = tuple(router_keys) if router_keys is not None else PROPOSAL_ALL_ROUTERS
    seeds = sorted(int(s) for s in work["seed"].unique())

    ref_tracks = None
    parts = []
    for s_val in seeds:
        sub = work[work["seed"] == s_val].copy()
        cur_tracks = (
            sub.sort_values([group_col, "condition", "track_id"])[[group_col, "condition", "track_id"]]
            .reset_index(drop=True)
        )
        if ref_tracks is None:
            ref_tracks = cur_tracks
        elif not cur_tracks.equals(ref_tracks):
            raise AssertionError(f"Seed {s_val} OOF track set/alignment differs from seed {seeds[0]}")
        res = evaluate_proposal_fixed_budget(sub, budgets=budgets, router_keys=keys, group_col=group_col)
        res["seed"] = int(s_val)
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


def build_multiseed_contrasts(
    fixed_all_df: pd.DataFrame,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-(seed, fold) contrasts and cross-seed summary (separating ROI−Margin and ROI−g0)."""
    if fixed_all_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    work = fixed_all_df.copy()
    if "seed" not in work.columns:
        work["seed"] = 0
    work = work[
        (work["condition"].astype(str) == str(condition))
        & np.isclose(work["budget"].astype(float), float(budget), atol=1e-9)
    ].copy()
    if work.empty:
        raise ValueError(f"No rows for condition={condition!r}, budget={budget} in fixed_all_df")

    seeds = sorted(int(s) for s in work["seed"].unique())
    track_routers = [
        r for r in ("margin", "confidence", "g0", "g1_roi", "ridge_crop", "g1_roi_interact", "ridge_crop_interact")
        if r in set(work["router"].astype(str))
    ]
    by_seed_rows = []
    for s_val in seeds:
        sub_s = work[work["seed"] == s_val].copy()
        fc = build_rq1_fold_contrasts(sub_s, budget=budget, condition=condition, group_col=group_col)
        fc["seed"] = int(s_val)
        for r_key in ("ridge_crop", "g1_roi_interact", "ridge_crop_interact"):
            if r_key not in track_routers:
                continue
            r_df = sub_s[sub_s["router"].astype(str) == r_key].set_index(group_col)
            nets, accs = [], []
            for grp_val in fc[group_col]:
                if grp_val == "pooled":
                    tot_n = int(fc[fc[group_col] == "pooled"]["n_tracks"].iloc[0])
                    tot_net = float(r_df["net_correct_gain"].sum())
                    tot_acc = 100.0 * float((r_df["accuracy"] * r_df["n_tracks"]).sum()) / float(tot_n)
                    nets.append(_clean_int_or_float(tot_net))
                    accs.append(tot_acc)
                else:
                    g_key = int(grp_val) if str(grp_val).isdigit() else grp_val
                    nets.append(_clean_int_or_float(float(r_df.loc[g_key, "net_correct_gain"])))
                    accs.append(100.0 * float(r_df.loc[g_key, "accuracy"]))
            fc[f"{r_key}_net_gain"] = nets
            fc[f"{r_key}_acc_pct"] = accs
        if "g1_roi_interact_net_gain" in fc.columns:
            fc["roi_interact_minus_g1_roi_net_gain"] = fc["g1_roi_interact_net_gain"] - fc["g1_roi_net_gain"]
            fc["roi_interact_minus_g1_roi_pp"] = fc["g1_roi_interact_acc_pct"] - fc["g1_roi_acc_pct"]
            fc["roi_interact_minus_g0_net_gain"] = fc["g1_roi_interact_net_gain"] - fc["g0_net_gain"]
            fc["roi_interact_minus_g0_pp"] = fc["g1_roi_interact_acc_pct"] - fc["g0_acc_pct"]
        if "ridge_crop_interact_net_gain" in fc.columns:
            fc["crop_interact_minus_crop_net_gain"] = fc["ridge_crop_interact_net_gain"] - fc["ridge_crop_net_gain"]
            fc["crop_interact_minus_crop_pp"] = fc["ridge_crop_interact_acc_pct"] - fc["ridge_crop_acc_pct"]
            fc["crop_interact_minus_g0_net_gain"] = fc["ridge_crop_interact_net_gain"] - fc["g0_net_gain"]
            fc["crop_interact_minus_g0_pp"] = fc["ridge_crop_interact_acc_pct"] - fc["g0_acc_pct"]
        by_seed_rows.append(fc)

    by_seed_fold_df = pd.concat(by_seed_rows, ignore_index=True)

    pooled_df = by_seed_fold_df[by_seed_fold_df[group_col] == "pooled"].sort_values("seed").reset_index(drop=True)
    contrast_specs = [
        ("g1_roi_vs_margin", "Ridge + ROI (g1_roi) − Margin (Chính H1)", "primary", "roi_minus_margin_net_gain", "roi_minus_margin_pp"),
        ("g1_roi_vs_g0", "Ridge + ROI (g1_roi) − Ridge xác suất (g0) (Giá trị ROI)", "secondary_clean", "roi_minus_g0_net_gain", "roi_minus_g0_pp"),
    ]
    if "ridge_crop_net_gain" in pooled_df.columns:
        pooled_df["crop_minus_margin_net_gain"] = pooled_df["ridge_crop_net_gain"] - pooled_df["margin_net_gain"]
        pooled_df["crop_minus_margin_pp"] = pooled_df["ridge_crop_acc_pct"] - pooled_df["margin_acc_pct"]
        pooled_df["crop_minus_g0_net_gain"] = pooled_df["ridge_crop_net_gain"] - pooled_df["g0_net_gain"]
        pooled_df["crop_minus_g0_pp"] = pooled_df["ridge_crop_acc_pct"] - pooled_df["g0_acc_pct"]
        contrast_specs.extend([
            ("ridge_crop_vs_margin", "Ridge + crop − Margin", "secondary_clean", "crop_minus_margin_net_gain", "crop_minus_margin_pp"),
            ("ridge_crop_vs_g0", "Ridge + crop − Ridge xác suất (g0)", "secondary_clean", "crop_minus_g0_net_gain", "crop_minus_g0_pp"),
        ])
    if "roi_interact_minus_g0_net_gain" in pooled_df.columns:
        contrast_specs.extend([
            ("g1_roi_interact_vs_g0", "Ridge + ROI + ROI×Margin − g0 (Thăm dò)", "exploratory_interaction", "roi_interact_minus_g0_net_gain", "roi_interact_minus_g0_pp"),
            ("g1_roi_interact_vs_g1_roi", "Ridge + ROI + ROI×Margin − g1_roi (Thăm dò)", "exploratory_interaction", "roi_interact_minus_g1_roi_net_gain", "roi_interact_minus_g1_roi_pp"),
        ])
    if "crop_interact_minus_g0_net_gain" in pooled_df.columns:
        contrast_specs.extend([
            ("ridge_crop_interact_vs_g0", "Ridge + crop + crop×Margin − g0 (Thăm dò)", "exploratory_interaction", "crop_interact_minus_g0_net_gain", "crop_interact_minus_g0_pp"),
            ("ridge_crop_interact_vs_ridge_crop", "Ridge + crop + crop×Margin − Ridge + crop (Thăm dò)", "exploratory_interaction", "crop_interact_minus_crop_net_gain", "crop_interact_minus_crop_pp"),
        ])

    summary_rows = []
    for cmp_key, label, family, net_col, pp_col in contrast_specs:
        nets = pooled_df[net_col].to_numpy(dtype=np.float64)
        pps = pooled_df[pp_col].to_numpy(dtype=np.float64)
        row = {
            "comparison": cmp_key,
            "label": label,
            "family": family,
            "condition": str(condition),
            "budget": float(budget),
            "n_tracks_per_seed": int(pooled_df["n_tracks"].iloc[0]),
            "k_per_seed": int(pooled_df["k"].iloc[0]),
            "n_seeds": int(len(seeds)),
            "seeds": ",".join(str(s) for s in seeds),
            "mean_net_diff": float(np.mean(nets)),
            "sd_net_diff": float(np.std(nets, ddof=1)) if len(nets) > 1 else 0.0,
            "min_net_diff": float(np.min(nets)),
            "max_net_diff": float(np.max(nets)),
            "mean_diff_pp": float(np.mean(pps)),
            "sd_diff_pp": float(np.std(pps, ddof=1)) if len(pps) > 1 else 0.0,
            "min_diff_pp": float(np.min(pps)),
            "max_diff_pp": float(np.max(pps)),
        }
        for s_val, n_val, p_val in zip(pooled_df["seed"].tolist(), nets.tolist(), pps.tolist()):
            row[f"seed_{int(s_val)}_net_diff"] = _clean_int_or_float(n_val)
            row[f"seed_{int(s_val)}_diff_pp"] = float(p_val)
        summary_rows.append(row)

    return by_seed_fold_df, pd.DataFrame(summary_rows)


def evaluate_roi_size_stratification(
    dev_fit_all_df: pd.DataFrame,
    oof_all_df: pd.DataFrame,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    routers=("g1_roi", "g0", "margin", "confidence", "ridge_crop", "g1_roi_interact", "ridge_crop_interact"),
    size_col: str = "log_roi_area",
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratify test tracks by dev_fit-learned tertiles after selecting whole-fold top-k masks.

    Returns (by_seed_df, summary_df, thresholds_df).
    """
    from .routers import PROPOSAL_DISPLAY_LABELS

    if dev_fit_all_df.empty or oof_all_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if size_col not in dev_fit_all_df.columns or size_col not in oof_all_df.columns:
        raise ValueError(f"Missing size_col={size_col!r} for stratification")

    oof_sub = oof_all_df[oof_all_df["condition"].astype(str) == str(condition)].copy()
    if "seed" not in oof_sub.columns:
        oof_sub["seed"] = 0
    if group_col not in oof_sub.columns:
        oof_sub[group_col] = 0

    fit_work = dev_fit_all_df.copy()
    if "seed" not in fit_work.columns:
        fit_work["seed"] = int(oof_sub["seed"].iloc[0])
    if group_col not in fit_work.columns:
        fit_work[group_col] = 0
    if "condition" in fit_work.columns:
        fit_work = fit_work[fit_work["condition"].astype(str) == "clean_clean"].copy()

    # Learn 1/3 and 2/3 tertile thresholds strictly on dev_fit of each fold (independent of test & seed).
    ref_seed = int(sorted(fit_work["seed"].unique())[0])
    fit_ref = fit_work[fit_work["seed"] == ref_seed]
    thresholds = {}
    thresh_rows = []
    for grp_val, grp_fit in fit_ref.groupby(group_col, sort=True):
        vals = pd.to_numeric(grp_fit[size_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            raise ValueError(f"Need >=1 dev_fit track in {group_col}={grp_val} to compute tertiles")
        q33, q67 = [float(x) for x in np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])]
        thresholds[int(grp_val)] = (q33, q67)
        thresh_rows.append({
            group_col: int(grp_val),
            "size_col": str(size_col),
            "n_dev_fit": int(len(vals)),
            "q33_log": q33,
            "q67_log": q67,
            "q33_area_px2": float(np.exp(q33)),
            "q67_area_px2": float(np.exp(q67)),
        })
    thresholds_df = pd.DataFrame(thresh_rows)

    strata_order = [("small", "Nhỏ (≤1/3)"), ("medium", "Vừa (1/3–2/3)"), ("large", "Lớn (>2/3)")]
    active_routers = tuple(r for r in routers if r in set(routers))
    if "g0" not in active_routers:
        active_routers = ("g0", *active_routers)

    seeds = sorted(int(s) for s in oof_sub["seed"].unique())
    by_seed_rows = []

    for s_val in seeds:
        s_oof = oof_sub[oof_sub["seed"] == s_val]
        fold_accum: dict[tuple[str, str], dict] = {}

        for grp_val, block in s_oof.groupby(group_col, sort=True):
            grp_int = int(grp_val)
            q33, q67 = thresholds[grp_int]
            n_f = len(block)
            k_f = budget_k(n_f, float(budget))
            ids = block["track_id"].to_numpy()
            tie_keys = _tie_keys_from_df(block)
            y = block["class_id"].to_numpy(dtype=np.int64)
            p0_ok = (block["p0"].to_numpy(dtype=np.int64) == y).astype(np.int64)
            pf_ok = (block["pf"].to_numpy(dtype=np.int64) == y).astype(np.int64)
            gain = pf_ok - p0_ok
            sz = block[size_col].to_numpy(dtype=np.float64)
            stratum_masks = {
                "small": sz <= q33,
                "medium": (sz > q33) & (sz <= q67),
                "large": sz > q67,
            }
            if int(sum(int(m.sum()) for m in stratum_masks.values())) != n_f:
                raise AssertionError(f"Strata partition mismatch in fold {grp_int}")

            # Select top-k on the ENTIRE fold first before slicing by size stratum.
            scores = proposal_router_scores(block, router_keys=active_routers)
            fold_masks = {
                r_key: select_topk_mask(scores[r_key], ids, k_f, tie_keys=tie_keys)
                for r_key in active_routers
            }
            m_g0 = fold_masks["g0"]

            for r_key in active_routers:
                m_r = fold_masks[r_key]
                sum_n_check = 0
                sum_sel_check = 0
                sum_net_check = 0
                for st_key, _ in strata_order:
                    sm = stratum_masks[st_key]
                    n_st = int(sm.sum())
                    sel_r = m_r & sm
                    sel_g0 = m_g0 & sm
                    fixed_r = int(np.sum(sel_r & (gain == 1)))
                    intro_r = int(np.sum(sel_r & (gain == -1)))
                    net_r = fixed_r - intro_r
                    fixed_g0 = int(np.sum(sel_g0 & (gain == 1)))
                    intro_g0 = int(np.sum(sel_g0 & (gain == -1)))
                    net_g0 = fixed_g0 - intro_g0
                    sum_n_check += n_st
                    sum_sel_check += int(sel_r.sum())
                    sum_net_check += net_r

                    acc_key = (r_key, st_key)
                    slot = fold_accum.setdefault(acc_key, {
                        "n_tracks": 0, "k_total": 0, "n_total": 0,
                        "n_selected": 0, "fixed_errors": 0, "introduced_errors": 0, "net_correct_gain": 0,
                        "n_selected_g0": 0, "fixed_g0": 0, "intro_g0": 0, "net_gain_g0": 0,
                    })
                    slot["n_tracks"] += n_st
                    slot["k_total"] += k_f
                    slot["n_total"] += n_f
                    slot["n_selected"] += int(sel_r.sum())
                    slot["fixed_errors"] += fixed_r
                    slot["introduced_errors"] += intro_r
                    slot["net_correct_gain"] += net_r
                    slot["n_selected_g0"] += int(sel_g0.sum())
                    slot["fixed_g0"] += fixed_g0
                    slot["intro_g0"] += intro_g0
                    slot["net_gain_g0"] += net_g0

                if sum_n_check != n_f or sum_sel_check != k_f or sum_net_check != int(gain[m_r].sum()):
                    raise AssertionError(
                        f"Strata sum mismatch in seed={s_val}, fold={grp_int}, router={r_key}"
                    )

        for r_key in active_routers:
            for st_key, st_label in strata_order:
                slot = fold_accum[(r_key, st_key)]
                n_st = max(1, slot["n_tracks"])
                n_tot = max(1, slot["n_total"])
                k_tot = max(1, slot["k_total"])
                net_diff_g0 = slot["net_correct_gain"] - slot["net_gain_g0"]
                by_seed_rows.append({
                    "seed": int(s_val),
                    "size_col": str(size_col),
                    "condition": str(condition),
                    "budget": float(budget),
                    "router": str(r_key),
                    "router_label": PROPOSAL_DISPLAY_LABELS.get(r_key, r_key),
                    "stratum": st_key,
                    "stratum_label": st_label,
                    "n_tracks": int(slot["n_tracks"]),
                    "k_total": int(slot["k_total"]),
                    "n_selected": int(slot["n_selected"]),
                    "share_of_budget_pct": 100.0 * float(slot["n_selected"]) / float(k_tot),
                    "stratum_defer_rate_pct": 100.0 * float(slot["n_selected"]) / float(n_st),
                    "fixed_errors": int(slot["fixed_errors"]),
                    "introduced_errors": int(slot["introduced_errors"]),
                    "net_correct_gain": int(slot["net_correct_gain"]),
                    "n_selected_g0": int(slot["n_selected_g0"]),
                    "delta_selected_vs_g0": int(slot["n_selected"] - slot["n_selected_g0"]),
                    "net_gain_g0": int(slot["net_gain_g0"]),
                    "net_diff_vs_g0": int(net_diff_g0),
                    "diff_vs_g0_stratum_pp": 100.0 * float(net_diff_g0) / float(n_st),
                    "diff_vs_g0_total_pp": 100.0 * float(net_diff_g0) / float(n_tot),
                    "analysis_role": "exploratory_post_review",
                })

    by_seed_df = pd.DataFrame(by_seed_rows)
    summary_rows = []
    for r_key in active_routers:
        for st_key, st_label in strata_order:
            sub = by_seed_df[(by_seed_df["router"] == r_key) & (by_seed_df["stratum"] == st_key)].sort_values("seed")
            if sub.empty:
                continue
            sel_arr = sub["n_selected"].to_numpy(dtype=np.float64)
            dsel_arr = sub["delta_selected_vs_g0"].to_numpy(dtype=np.float64)
            fix_arr = sub["fixed_errors"].to_numpy(dtype=np.float64)
            int_arr = sub["introduced_errors"].to_numpy(dtype=np.float64)
            net_arr = sub["net_correct_gain"].to_numpy(dtype=np.float64)
            diff_g0_arr = sub["net_diff_vs_g0"].to_numpy(dtype=np.float64)
            diff_pp_arr = sub["diff_vs_g0_total_pp"].to_numpy(dtype=np.float64)
            summary_rows.append({
                "size_col": str(size_col),
                "condition": str(condition),
                "budget": float(budget),
                "router": str(r_key),
                "router_label": PROPOSAL_DISPLAY_LABELS.get(r_key, r_key),
                "stratum": st_key,
                "stratum_label": st_label,
                "n_tracks": int(sub["n_tracks"].iloc[0]),
                "n_seeds": int(len(sub)),
                "mean_selected": float(np.mean(sel_arr)),
                "mean_selected_g0": float(sub["n_selected_g0"].mean()),
                "mean_delta_selected_vs_g0": float(np.mean(dsel_arr)),
                "mean_fixed_errors": float(np.mean(fix_arr)),
                "mean_introduced_errors": float(np.mean(int_arr)),
                "mean_net_gain": float(np.mean(net_arr)),
                "mean_net_diff_vs_g0": float(np.mean(diff_g0_arr)),
                "sd_net_diff_vs_g0": float(np.std(diff_g0_arr, ddof=1)) if len(diff_g0_arr) > 1 else 0.0,
                "min_net_diff_vs_g0": float(np.min(diff_g0_arr)),
                "max_net_diff_vs_g0": float(np.max(diff_g0_arr)),
                "mean_diff_vs_g0_total_pp": float(np.mean(diff_pp_arr)),
                "analysis_role": "exploratory_post_review",
            })
    return by_seed_df, pd.DataFrame(summary_rows), thresholds_df


def evaluate_lighting_subgroups(
    oof_all_df: pd.DataFrame,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    router_keys=("confidence", "margin", "g0", "g1_roi", "ridge_crop", "ridge_roi_only"),
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate fixed-budget top-k accuracy and Oracle gaps separately by natural lighting (day vs night)."""
    from .routers import PROPOSAL_DISPLAY_LABELS

    if oof_all_df.empty or "lighting_condition" not in oof_all_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    work = oof_all_df[
        (oof_all_df["condition"].astype(str) == str(condition))
        & oof_all_df["lighting_condition"].notna()
    ].copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()
    if "seed" not in work.columns:
        work["seed"] = 0
    if group_col not in work.columns:
        work[group_col] = 0

    keys = tuple(router_keys)
    by_seed_rows = []
    for light_val, light_df in work.groupby("lighting_condition", sort=True):
        fixed_l = evaluate_multiseed_fixed_budget(
            light_df, budgets=(float(budget),), router_keys=keys, group_col=group_col
        )
        if fixed_l.empty:
            continue
        for s_val, s_grp in fixed_l.groupby("seed", sort=True):
            # Pool across folds by track count for this (seed, lighting_condition).
            n_tot = int(s_grp[s_grp["router"] == keys[0]]["n_tracks"].sum())
            if n_tot <= 0:
                continue
            oracle_sub = s_grp[s_grp["router"] == "oracle"]
            oracle_acc = float((oracle_sub["accuracy"] * oracle_sub["n_tracks"]).sum()) / float(n_tot)
            f0_acc = float((oracle_sub["f0_accuracy"] * oracle_sub["n_tracks"]).sum()) / float(n_tot)
            ab_acc = float((oracle_sub["always_both_accuracy"] * oracle_sub["n_tracks"]).sum()) / float(n_tot)

            net_by_r = {
                str(r): float(r_grp["net_correct_gain"].sum())
                for r, r_grp in s_grp.groupby("router", sort=False)
            }
            for r_key, r_grp in s_grp.groupby("router", sort=False):
                acc_r = float((r_grp["accuracy"] * r_grp["n_tracks"]).sum()) / float(n_tot)
                net_r = float(r_grp["net_correct_gain"].sum())
                by_seed_rows.append({
                    "seed": int(s_val),
                    "lighting_condition": str(light_val),
                    "condition": str(condition),
                    "budget": float(budget),
                    "router": str(r_key),
                    "label": PROPOSAL_DISPLAY_LABELS.get(str(r_key), str(r_key)),
                    "n_tracks": int(n_tot),
                    "k_total": int(r_grp["k"].sum()),
                    "accuracy_pct": 100.0 * acc_r,
                    "f0_accuracy_pct": 100.0 * f0_acc,
                    "always_both_accuracy_pct": 100.0 * ab_acc,
                    "oracle_accuracy_pct": 100.0 * oracle_acc,
                    "oracle_gap_pp": 100.0 * (oracle_acc - acc_r),
                    "fixed_errors": float(r_grp["fixed_errors"].sum()),
                    "introduced_errors": float(r_grp["introduced_errors"].sum()),
                    "net_correct_gain": net_r,
                    "roi_minus_margin_pp": (
                        100.0 * (net_by_r["g1_roi"] - net_by_r["margin"]) / float(n_tot)
                        if "g1_roi" in net_by_r and "margin" in net_by_r else np.nan
                    ),
                    "roi_minus_g0_pp": (
                        100.0 * (net_by_r["g1_roi"] - net_by_r["g0"]) / float(n_tot)
                        if "g1_roi" in net_by_r and "g0" in net_by_r else np.nan
                    ),
                })

    by_seed_df = pd.DataFrame(by_seed_rows)
    if by_seed_df.empty:
        return by_seed_df, pd.DataFrame()

    summary_rows = []
    for (light_val, r_key), grp in by_seed_df.groupby(["lighting_condition", "router"], sort=False):
        accs = grp["accuracy_pct"].to_numpy(dtype=np.float64)
        gaps = grp["oracle_gap_pp"].to_numpy(dtype=np.float64)
        nets = grp["net_correct_gain"].to_numpy(dtype=np.float64)
        summary_rows.append({
            "lighting_condition": str(light_val),
            "condition": str(condition),
            "budget": float(budget),
            "router": str(r_key),
            "label": str(grp["label"].iloc[0]),
            "n_tracks_per_seed": int(grp["n_tracks"].iloc[0]),
            "k_per_seed": int(grp["k_total"].iloc[0]),
            "n_seeds": int(len(grp)),
            "mean_acc_pct": float(np.mean(accs)),
            "sd_acc_pct": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "mean_f0_acc_pct": float(grp["f0_accuracy_pct"].mean()),
            "mean_always_both_acc_pct": float(grp["always_both_accuracy_pct"].mean()),
            "mean_oracle_acc_pct": float(grp["oracle_accuracy_pct"].mean()),
            "mean_oracle_gap_pp": float(np.mean(gaps)),
            "mean_net_gain": float(np.mean(nets)),
            "mean_roi_minus_margin_pp": float(grp["roi_minus_margin_pp"].mean()),
            "mean_roi_minus_g0_pp": float(grp["roi_minus_g0_pp"].mean()),
        })
    return by_seed_df, pd.DataFrame(summary_rows)


def evaluate_day_to_night_transfer(
    dev_fit_all_df: pd.DataFrame,
    cal_all_df: pd.DataFrame,
    oof_all_df: pd.DataFrame,
    cfg: dict,
    budget: float = PRIMARY_BUDGET,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> pd.DataFrame:
    """Train & calibrate routers strictly on day clips, then evaluate on day vs night test tracks."""
    from .policies import build_proposal_online_rules, offline_outcomes
    from .routers import PROPOSAL_DISPLAY_LABELS, fit_proposal_routers

    req_dfs = (dev_fit_all_df, cal_all_df, oof_all_df)
    if any(df.empty or "lighting_condition" not in df.columns for df in req_dfs):
        return pd.DataFrame()

    fit_sub = dev_fit_all_df[dev_fit_all_df["condition"].astype(str) == "clean_clean"].copy()
    cal_sub = cal_all_df[cal_all_df["condition"].astype(str) == "clean_clean"].copy()
    oof_sub = oof_all_df[oof_all_df["condition"].astype(str) == str(condition)].copy()
    if fit_sub.empty or cal_sub.empty or oof_sub.empty:
        return pd.DataFrame()

    for df in (fit_sub, cal_sub, oof_sub):
        if "seed" not in df.columns:
            df["seed"] = 17
        if group_col not in df.columns:
            df[group_col] = 0

    seeds = sorted(int(s) for s in set(fit_sub["seed"].unique()) & set(cal_sub["seed"].unique()) & set(oof_sub["seed"].unique()))
    routers = ("confidence", "margin", "g0", "g1_roi")
    p_cfg = cfg.get("proposal", cfg)
    cfg_b = {**cfg, "defer_budget": float(budget), "proposal": {**p_cfg, "defer_budget": float(budget)}}

    per_seed_rows = []
    for s_val in seeds:
        f_s = fit_sub[fit_sub["seed"] == s_val]
        c_s = cal_sub[cal_sub["seed"] == s_val]
        o_s = oof_sub[oof_sub["seed"] == s_val]
        folds = sorted(int(f) for f in o_s[group_col].unique())

        accum: dict[tuple[str, str, str], dict] = {}
        for f_id in folds:
            fit_day = f_s[(f_s[group_col] == f_id) & (f_s["lighting_condition"].astype(str) == "day")].reset_index(drop=True)
            cal_day = c_s[(c_s[group_col] == f_id) & (c_s["lighting_condition"].astype(str) == "day")].reset_index(drop=True)
            if len(fit_day) < 2 or len(cal_day) < 1:
                continue

            bundle, _ = fit_proposal_routers(fit_day, cal_day, cfg_b, fold=f_id, seed=s_val)
            cal_scores = bundle.score_frame0(cal_day)
            cal_scored = cal_day.copy()
            for r_k, arr in cal_scores.items():
                cal_scored[f"score_{r_k}"] = arr
            rules = build_proposal_online_rules(cal_scored, cfg_b, router_keys=routers)
            rule_map = {r.base_router(): r for r in rules if r.base_router() in routers}

            for light_val in sorted(o_s["lighting_condition"].astype(str).unique()):
                blk = o_s[(o_s[group_col] == f_id) & (o_s["lighting_condition"].astype(str) == light_val)].reset_index(drop=True)
                if blk.empty:
                    continue
                n_b = len(blk)
                k_b = budget_k(n_b, float(budget))
                ids = blk["track_id"].to_numpy()
                tk = _tie_keys_from_df(blk)
                y = blk["class_id"].to_numpy(dtype=np.int64)
                p0_ok = (blk["p0"].to_numpy(dtype=np.int64) == y).astype(np.int64)
                pf_ok = (blk["pf"].to_numpy(dtype=np.int64) == y).astype(np.int64)
                sc_map = bundle.score_frame0(blk)
                blk_sc = blk.copy()
                for r_k, arr in sc_map.items():
                    blk_sc[f"score_{r_k}"] = arr

                for r_k in routers:
                    # 1. Fixed top-k quota inside test lighting block
                    m_topk = select_topk_mask(sc_map[r_k], ids, k_b, tie_keys=tk)
                    ok_topk = np.where(m_topk, pf_ok, p0_ok)
                    slot1 = accum.setdefault(("fixed_topk", light_val, r_k), {
                        "n": 0, "ok": 0, "f0_ok": 0, "ab_ok": 0, "defers": 0, "net": 0,
                    })
                    slot1["n"] += n_b
                    slot1["ok"] += int(ok_topk.sum())
                    slot1["f0_ok"] += int(p0_ok.sum())
                    slot1["ab_ok"] += int(pf_ok.sum())
                    slot1["defers"] += int(m_topk.sum())
                    slot1["net"] += int(ok_topk.sum() - p0_ok.sum())

                    # 2. Day-calibrated scalar threshold transfer
                    _, m_thr, pred_thr = offline_outcomes(rule_map[r_k], blk_sc, bundle, seed=s_val)
                    ok_thr = (pred_thr == y).astype(np.int64)
                    slot2 = accum.setdefault(("day_calibrated_threshold", light_val, r_k), {
                        "n": 0, "ok": 0, "f0_ok": 0, "ab_ok": 0, "defers": 0, "net": 0,
                    })
                    slot2["n"] += n_b
                    slot2["ok"] += int(ok_thr.sum())
                    slot2["f0_ok"] += int(p0_ok.sum())
                    slot2["ab_ok"] += int(pf_ok.sum())
                    slot2["defers"] += int(m_thr.sum())
                    slot2["net"] += int(ok_thr.sum() - p0_ok.sum())

        for (regime, light_val, r_k), sl in accum.items():
            n_tot = max(1, sl["n"])
            per_seed_rows.append({
                "seed": int(s_val),
                "eval_regime": regime,
                "train_lighting": "day",
                "test_lighting": light_val,
                "condition": str(condition),
                "router": r_k,
                "label": PROPOSAL_DISPLAY_LABELS.get(r_k, r_k),
                "n_tracks": int(sl["n"]),
                "acc_pct": 100.0 * float(sl["ok"]) / float(n_tot),
                "f0_acc_pct": 100.0 * float(sl["f0_ok"]) / float(n_tot),
                "always_both_acc_pct": 100.0 * float(sl["ab_ok"]) / float(n_tot),
                "defer_rate_pct": 100.0 * float(sl["defers"]) / float(n_tot),
                "net_correct_gain": int(sl["net"]),
            })

    per_seed_df = pd.DataFrame(per_seed_rows)
    if per_seed_df.empty:
        return per_seed_df

    out_rows = []
    for (regime, light_val, r_k), grp in per_seed_df.groupby(["eval_regime", "test_lighting", "router"], sort=False):
        accs = grp["acc_pct"].to_numpy(dtype=np.float64)
        out_rows.append({
            "eval_regime": regime,
            "train_lighting": "day",
            "test_lighting": light_val,
            "condition": str(condition),
            "router": r_k,
            "label": str(grp["label"].iloc[0]),
            "n_tracks_per_seed": int(grp["n_tracks"].iloc[0]),
            "n_seeds": int(len(grp)),
            "mean_acc_pct": float(np.mean(accs)),
            "sd_acc_pct": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "mean_f0_acc_pct": float(grp["f0_acc_pct"].mean()),
            "mean_always_both_acc_pct": float(grp["always_both_acc_pct"].mean()),
            "mean_defer_rate_pct": float(grp["defer_rate_pct"].mean()),
            "mean_net_gain": float(grp["net_correct_gain"].mean()),
        })
    return pd.DataFrame(out_rows)


def evaluate_rq2_by_lighting(
    oof_df: pd.DataFrame,
    condition_pairs=(("clean_clean", "clean_blur"), ("blur_clean", "blur_blur")),
    router_keys=("confidence", "margin", "g0", "g1_roi"),
    budget: float = PRIMARY_BUDGET,
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run RQ2 Dual-Oracle per lighting subset and compare real day/night vs synthetic shifts."""
    if oof_df.empty or "lighting_condition" not in oof_df.columns:
        return pd.DataFrame(), pd.DataFrame()

    dual_parts = []
    for light_val, l_df in oof_df.groupby("lighting_condition", sort=True):
        present = set(l_df["condition"].astype(str))
        valid_pairs = [(a, b) for a, b in condition_pairs if a in present and b in present]
        if not valid_pairs:
            continue
        # Keep only folds that have rows for both conditions in each pair.
        try:
            pooled_l, _ = evaluate_rq2_dual_oracle(
                l_df, condition_pairs=valid_pairs, router_keys=router_keys, budget=budget, group_col=group_col
            )
            if not pooled_l.empty:
                pooled_l["lighting_condition"] = str(light_val)
                dual_parts.append(pooled_l)
        except ValueError:
            continue

    dual_df = pd.concat(dual_parts, ignore_index=True) if dual_parts else pd.DataFrame()

    # Single-condition Oracle vs router comparison across real lighting and synthetic shifts.
    comp_rows = []
    work = oof_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0
    for (cond_val, light_val), blk in work.groupby(["condition", "lighting_condition"], sort=True):
        eval_res = evaluate_proposal_fixed_budget(
            blk, budgets=(float(budget),), router_keys=router_keys, group_col=group_col
        )
        if eval_res.empty:
            continue
        n_tot = int(eval_res[eval_res["router"] == "oracle"]["n_tracks"].sum())
        if n_tot <= 0:
            continue
        o_sub = eval_res[eval_res["router"] == "oracle"]
        o_acc = 100.0 * float((o_sub["accuracy"] * o_sub["n_tracks"]).sum()) / float(n_tot)
        f0_acc = 100.0 * float((o_sub["f0_accuracy"] * o_sub["n_tracks"]).sum()) / float(n_tot)
        ab_acc = 100.0 * float((o_sub["always_both_accuracy"] * o_sub["n_tracks"]).sum()) / float(n_tot)
        for r_k in router_keys:
            r_sub = eval_res[eval_res["router"] == r_k]
            r_acc = 100.0 * float((r_sub["accuracy"] * r_sub["n_tracks"]).sum()) / float(n_tot)
            comp_rows.append({
                "condition": str(cond_val),
                "lighting_condition": str(light_val),
                "degradation_source": "real_lighting" if str(cond_val) == "clean_clean" else "synthetic_plus_lighting",
                "router": str(r_k),
                "n_tracks": n_tot,
                "k_total": int(r_sub["k"].sum()),
                "f0_acc_pct": f0_acc,
                "always_both_acc_pct": ab_acc,
                "router_acc_pct": r_acc,
                "oracle_acc_pct": o_acc,
                "oracle_gap_pp": o_acc - r_acc,
                "router_gain_pp": r_acc - f0_acc,
                "oracle_gain_pp": o_acc - f0_acc,
            })

    return dual_df, pd.DataFrame(comp_rows)
