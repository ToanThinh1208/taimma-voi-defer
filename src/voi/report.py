import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .data import CONDITIONS, OOD

RQ1_FAMILY = ("window", "single", "random_acquire", "gate_no_qcost")
RQ2_FAMILY = ("gate_rq2", "gate")


def write_table(table, path):
    tmp = path.with_name("." + path.name + ".tmp")
    if path.suffix == ".parquet":
        table.to_parquet(tmp, index=False)
    else:
        table.to_csv(tmp, index=False)
    os.replace(tmp, path)


def holm_bonferroni(pvals):
    """Holm step-down adjusted p-values preserving NaN entries."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full_like(arr, np.nan)
    valid = np.where(~np.isnan(arr))[0]
    if len(valid) == 0:
        return out
    order = valid[np.argsort(arr[valid])]
    m = len(order)
    adj = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * arr[idx])
        adj[rank] = val if rank == 0 else max(adj[rank - 1], val)
    out[order] = adj
    return out


def paired(values, rng, samples):
    """Paired bootstrap mean, 95% CI, two-sided p-value, and leave-one-out sign sensitivity."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0, 0.0, 0.0, 1.0, False
    means = []
    for start in range(0, samples, 100):
        ids = rng.integers(0, len(values), size=(min(100, samples - start), len(values)))
        means.extend(values[ids].mean(axis=1))
    means = np.asarray(means, dtype=float)
    low, high = np.quantile(means, [0.025, 0.975])
    if np.all(values == 0):
        p_two = 1.0
    else:
        p_le = float(np.mean(means <= 0.0))
        p_ge = float(np.mean(means >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    sensitive = len(values) == 1 or np.any(np.sign(values.sum() - values) != np.sign(values.sum()))
    return float(values.mean()), float(low), float(high), p_two, bool(sensitive)


def _track_cluster_paired(frame_a, frame_b, col, scale, rng, samples):
    """Aggregate per-track differences across conditions before track-level bootstrap."""
    merged = pd.DataFrame({
        "track_id": frame_a.index.get_level_values("track_id").to_numpy(),
        "diff": scale * (frame_a[col].to_numpy(dtype=float) - frame_b[col].to_numpy(dtype=float)),
    })
    per_track = merged.groupby("track_id", sort=True)["diff"].mean().to_numpy()
    return paired(per_track, rng, samples)


def _disagreement_counts(block):
    dis = block[block.d0 != block.d1]
    if len(dis) == 0:
        return 0, 0, 0
    track_v = dis.groupby("track_id")["v"].mean()
    return int(len(track_v)), int((track_v > 0).sum()), int((track_v < 0).sum())


def _ci_verdict(lo, hi):
    if lo >= 1.0:
        return "hỗ trợ mức tăng ≥ +1 điểm %"
    if hi < 1.0:
        if lo <= 0.0 <= hi:
            return "loại mục tiêu +1 điểm %; bất định về chiều (CI chứa 0)"
        if hi < 0.0:
            return "loại mục tiêu +1 điểm % (thấp hơn Confidence)"
        return "dương nhưng loại mục tiêu +1 điểm %"
    if lo <= 0.0 <= hi:
        return "bất định về chiều (CI chứa 0, chưa loại +1 điểm %)"
    return "dương nhưng chưa đạt biên +1 điểm %"


def _ci_verdict_dir2(lo, hi):
    if lo > 0.0:
        return "tăng dương (CI 95% > 0)"
    if hi < 0.0:
        return "giảm (CI 95% < 0)"
    return "bất định (CI chứa 0)"


def _seed_meta(protocol, seed):
    if not protocol:
        return {}, {}, {}
    info = protocol.get("seeds", {}).get(str(seed), {})
    return info.get("costs_ms", {}), info.get("latency_cal", {}), info.get("train_stats", {})


def _sort_condition_frame(df, id_conds):
    if df.empty:
        return df

    def order_cond(s):
        return s.map(
            lambda c: (0, c) if c == "id_pooled"
            else ((1, c) if c == "ood_pooled"
                  else ((2, c) if c in id_conds else (3, c)))
        )

    return df.sort_values(
        ["seed", "condition", "policy"],
        key=lambda col: order_cond(col) if col.name == "condition" else col,
    ).reset_index(drop=True)


def _plot_pareto_fusion(folder):
    sens_path = folder / "rq2_sensitivity.csv"
    if not sens_path.is_file():
        return
    sens_df = pd.read_csv(sens_path)
    if "fusion_mode" not in sens_df.columns or "router" not in sens_df.columns or sens_df.empty:
        return

    preferred = ["id_pooled", "blur_clean", "clean_blur", "ood_pooled"]
    available = [c for c in preferred if c in set(sens_df.condition)]
    if not available:
        available = sorted(sens_df.condition.unique())[:4]

    n_panels = len(available)
    ncols = min(2, n_panels)
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows), layout="constrained", squeeze=False)
    style_map = {
        ("confidence", "mean"): ("tab:blue", "o", "--", "Confidence + Mean"),
        ("confidence", "entropy_weighted"): ("tab:red", "s", "-", "Confidence + Entropy-Weighted"),
        ("confidence", "max_conf"): ("tab:orange", "^", "-.", "Confidence + Max-Conf"),
        ("g0_roi", "mean"): ("tab:cyan", "o", ":", "g0_roi + Mean"),
        ("g0_roi", "entropy_weighted"): ("tab:green", "D", "-", "g0_roi + Entropy-Weighted"),
    }

    agg = (
        sens_df.groupby(["condition", "router", "fusion_mode", "budget"], as_index=False)
        .agg(accuracy=("accuracy", "mean"), defer_rate=("defer_rate", "mean"), est_extra_ms=("est_extra_ms", "mean"))
    )

    for idx, cond in enumerate(available):
        ax = axes[idx // ncols][idx % ncols]
        sub = agg[agg.condition.eq(cond)]
        for (r_name, f_mode), (color, marker, ls, label) in style_map.items():
            pts = sub[(sub.router == r_name) & (sub.fusion_mode == f_mode) & (sub.budget > 0.0) & (sub.budget < 1.0)]
            if pts.empty:
                continue
            pts = pts.sort_values("defer_rate")
            ax.plot(100.0 * pts.defer_rate, 100.0 * pts.accuracy, color=color, marker=marker, linestyle=ls, label=label)

        ab_mean = sub[(sub.router == "always_both") & (sub.fusion_mode == "mean")]
        if not ab_mean.empty:
            ax.axhline(100.0 * float(ab_mean.accuracy.iloc[0]), color="tab:blue", linestyle=":", alpha=0.6, label="Always-Both Mean")
        ab_ew = sub[(sub.router == "always_both") & (sub.fusion_mode == "entropy_weighted")]
        if not ab_ew.empty:
            ax.axhline(100.0 * float(ab_ew.accuracy.iloc[0]), color="tab:red", linestyle=":", alpha=0.6, label="Always-Both Entropy-W")

        ax.set_title(cond)
        ax.set_xlabel("Deferral rate (%)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize="x-small", ncol=1)

    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.savefig(folder / "pareto_fusion.png", dpi=150)
    plt.close(fig)


def reports(folder, tracks, cfg, status, protocol=None, gpu_hours=0.0):
    write_table(tracks, folder / "track_results.parquet")
    rq1, rq2, fusion_ab = [], [], []
    id_conds = set(CONDITIONS.keys())
    ood_conds = set(OOD.keys())

    blocks = []
    for (seed, cond), block in tracks.groupby(["seed", "condition"]):
        blocks.append((int(seed), str(cond), block.copy()))
    for seed, seed_block in tracks[tracks.condition.isin(id_conds)].groupby("seed"):
        if seed_block.condition.nunique() >= 2:
            blocks.append((int(seed), "id_pooled", seed_block.copy()))
    for seed, seed_block in tracks[tracks.condition.isin(ood_conds)].groupby("seed"):
        if seed_block.condition.nunique() >= 2:
            blocks.append((int(seed), "ood_pooled", seed_block.copy()))

    for seed, cond, block in blocks:
        rng = np.random.default_rng(seed)
        costs_ms, latency_cal, train_stats = _seed_meta(protocol, seed)
        key_cols = ["track_id", "condition"]
        policies_present = set(block.policy.unique())
        has_gate = "gate" in policies_present
        has_dir2 = ("always_both__mean" in policies_present) or ("confidence__mean" in policies_present)

        if "confidence__mean" in policies_present:
            conf_name = "confidence__mean"
        elif "confidence" in policies_present:
            conf_name = "confidence"
        else:
            conf_name = sorted(policies_present)[0]

        ref = block[block.policy.eq(conf_name)].set_index(key_cols).sort_index()
        ref_index = ref.index
        conf = block[block.policy.eq(conf_name)].set_index(key_cols).reindex(ref_index)

        gate = block[block.policy.eq("gate")].set_index(key_cols).reindex(ref_index) if has_gate else None
        always_acq = (
            block[block.policy.eq("always_acquire")].set_index(key_cols).reindex(ref_index)
            if "always_acquire" in policies_present else None
        )
        ab_mean = (
            block[block.policy.eq("always_both__mean")].set_index(key_cols).reindex(ref_index)
            if "always_both__mean" in policies_present else None
        )

        c_gate = float(costs_ms.get("gate", 0.0))
        c_q = float(costs_ms.get("quality", 0.0))
        c_2 = float(costs_ms.get("defer", 0.0))
        r_a = (
            float(always_acq.defer.mean())
            if always_acq is not None and len(always_acq) and not always_acq.defer.isna().all()
            else np.nan
        )
        tol_ms = float(latency_cal.get("latency_tolerance_ms", np.nan))
        conf_mean_ms = float(conf.latency_ms.mean()) if len(conf) and not conf.latency_ms.isna().all() else np.nan
        always_acq_ms = (
            float(always_acq.latency_ms.mean())
            if always_acq is not None and len(always_acq) and not always_acq.latency_ms.isna().all()
            else np.nan
        )
        eval_vram = float(block.peak_vram_mb.max()) if "peak_vram_mb" in block.columns else 0.0
        peak_vram = max(eval_vram, float(train_stats.get("peak_vram_mb", 0.0) or 0.0))

        indep_dis, n_v_pos, n_v_neg = (
            _disagreement_counts(gate.reset_index()) if gate is not None else (0, 0, 0)
        )

        rq1_block = []
        rq2_block = []
        ab_block = []
        for name, rows in block.groupby("policy"):
            rows = rows.set_index(key_cols).reindex(ref_index)
            n_tracks = int(rows.index.get_level_values("track_id").nunique())
            macro_f1 = float(f1_score(rows.class_id, rows.replay_prediction, average="macro", zero_division=0))
            router_name = str(rows.router.iloc[0]) if "router" in rows.columns else str(name)
            f_mode = str(rows.fusion_mode.iloc[0]) if "fusion_mode" in rows.columns else "mean"
            f_tau = float(rows.fusion_tau.iloc[0]) if "fusion_tau" in rows.columns else 1.0

            if gate is not None:
                gain, lo, hi, p_rq1, sensitive = _track_cluster_paired(
                    gate, rows, "correct", 100.0, rng, cfg["bootstrap_samples"]
                )
                net, nlo, nhi, _, _ = _track_cluster_paired(
                    gate, rows, "utility", 1.0, rng, cfg["bootstrap_samples"]
                )
                rq1_block.append(dict(
                    seed=seed,
                    condition=cond,
                    policy=name,
                    rows=int(len(rows)),
                    tracks=n_tracks,
                    independent_disagreement_tracks=indep_dis,
                    n_v_pos=n_v_pos,
                    n_v_neg=n_v_neg,
                    acquisitions=int(rows.acquire.sum()),
                    acquire_rate=float(rows.acquire.mean()),
                    defer_rate=float(rows.defer.mean()),
                    changed=int(rows.changed.sum()),
                    added_defer=int(rows.added_defer.sum()) if "added_defer" in rows else 0,
                    cancelled_defer=int(rows.cancelled_defer.sum()) if "cancelled_defer" in rows else 0,
                    fixed_error=int(rows.fixed_error.sum()) if "fixed_error" in rows else 0,
                    introduced_error=int(rows.introduced_error.sum()) if "introduced_error" in rows else 0,
                    acquired_mean_v=float(rows.loc[rows.acquire, "v"].mean()) if rows.acquire.any() else np.nan,
                    accuracy=float(rows.correct.mean()),
                    macro_f1=macro_f1,
                    gate_minus_policy_pp=gain,
                    ci_low_pp=lo,
                    ci_high_pp=hi,
                    p_value=p_rq1,
                    p_holm=np.nan,
                    leave_one_out_sign_sensitive=sensitive,
                    gate_minus_policy_utility=net,
                    utility_ci_low=nlo,
                    utility_ci_high=nhi,
                ))

            if ab_mean is not None and str(name).startswith("always_both__"):
                ab_gain, ab_lo, ab_hi, p_ab, _ = _track_cluster_paired(
                    rows, ab_mean, "correct", 100.0, rng, cfg["bootstrap_samples"]
                )
                ab_ms, ab_tlo, ab_thi, _, _ = _track_cluster_paired(
                    rows, ab_mean, "latency_ms", 1.0, rng, cfg["bootstrap_samples"]
                )
                ab_block.append(dict(
                    seed=seed,
                    condition=cond,
                    policy=name,
                    fusion_mode=f_mode,
                    fusion_tau=f_tau,
                    rows=int(len(rows)),
                    tracks=n_tracks,
                    accuracy=float(rows.correct.mean()),
                    macro_f1=macro_f1,
                    minus_mean_fusion_pp=ab_gain,
                    ci_low_pp=ab_lo,
                    ci_high_pp=ab_hi,
                    p_value=p_ab,
                    p_holm=np.nan,
                    mean_ms=float(rows.latency_ms.mean()),
                    minus_mean_fusion_ms=ab_ms,
                    ci_low_ms=ab_tlo,
                    ci_high_ms=ab_thi,
                ))

            if len(conf) and not conf.correct.isna().all():
                c_gain, c_lo, c_hi, p_rq2, _ = _track_cluster_paired(
                    rows, conf, "correct", 100.0, rng, cfg["bootstrap_samples"]
                )
                c_ms, tlo, thi, _, _ = _track_cluster_paired(
                    rows, conf, "latency_ms", 1.0, rng, cfg["bootstrap_samples"]
                )
            else:
                c_gain = c_lo = c_hi = c_ms = tlo = thi = np.nan
                p_rq2 = np.nan

            p_acq = float(rows.acquire.mean())
            r_v = float(rows.defer.mean())
            r_v_extra = 0.0 if router_name == "frame15" else r_v
            uses_gate = name in ("gate", "gate_no_qcost", "gate_rq2")
            approx_sav = (
                (1.0 - p_acq) * c_q - (c_gate if uses_gate else 0.0) + (r_a - r_v_extra) * c_2
                if np.isfinite(r_a) else np.nan
            )
            actual_sav = (
                always_acq_ms - float(rows.latency_ms.mean())
                if np.isfinite(always_acq_ms) else np.nan
            )
            within_tol = (
                bool(abs(float(rows.latency_ms.mean()) - conf_mean_ms) <= tol_ms)
                if np.isfinite(tol_ms) and np.isfinite(conf_mean_ms) else True
            )
            rq2_block.append(dict(
                seed=seed,
                condition=cond,
                policy=name,
                router=router_name,
                fusion_mode=f_mode,
                fusion_tau=f_tau,
                rows=int(len(rows)),
                tracks=n_tracks,
                accuracy=float(rows.correct.mean()),
                macro_f1=macro_f1,
                mean_ms=float(rows.latency_ms.mean()),
                p50_ms=float(rows.latency_ms.median()),
                p95_ms=float(rows.latency_ms.quantile(0.95)),
                acquire_rate=p_acq,
                defer_rate=r_v,
                read15=int(rows.n_read15.sum()),
                quality=int(rows.n_quality.sum()),
                policy_minus_conf_pp=c_gain,
                ci_low_pp=c_lo,
                ci_high_pp=c_hi,
                p_value=p_rq2,
                p_holm=np.nan,
                policy_minus_conf_ms=c_ms,
                ci_low_ms=tlo,
                ci_high_ms=thi,
                approx_savings_vs_always_acquire_ms=approx_sav,
                actual_savings_vs_always_acquire_ms=actual_sav,
                within_latency_tolerance=within_tol,
                peak_vram_mb=peak_vram,
                gpu_hours=float(gpu_hours),
            ))

        if rq1_block:
            rq1_df_blk = pd.DataFrame(rq1_block)
            fam1 = rq1_df_blk.policy.isin(RQ1_FAMILY)
            if fam1.any():
                rq1_df_blk.loc[fam1, "p_holm"] = holm_bonferroni(rq1_df_blk.loc[fam1, "p_value"].to_numpy())
            rq1.append(rq1_df_blk)

        if ab_block:
            ab_df_blk = pd.DataFrame(ab_block)
            fam_ab = ab_df_blk.policy != "always_both__mean"
            if fam_ab.any():
                ab_df_blk.loc[fam_ab, "p_holm"] = holm_bonferroni(ab_df_blk.loc[fam_ab, "p_value"].to_numpy())
            fusion_ab.append(ab_df_blk)

        rq2_df_blk = pd.DataFrame(rq2_block)
        if has_dir2:
            fam2 = (~rq2_df_blk.policy.isin(["frame0", "frame15", "confidence__mean"])) & (
                ~rq2_df_blk.policy.str.startswith("always_both")
            )
        else:
            fam2 = rq2_df_blk.policy.isin(RQ2_FAMILY)
        if fam2.any():
            rq2_df_blk.loc[fam2, "p_holm"] = holm_bonferroni(rq2_df_blk.loc[fam2, "p_value"].to_numpy())
        rq2.append(rq2_df_blk)

    rq2_df = _sort_condition_frame(pd.concat(rq2, ignore_index=True), id_conds)
    write_table(rq2_df, folder / "rq2.csv")

    rq1_df = pd.DataFrame()
    if rq1:
        rq1_df = _sort_condition_frame(pd.concat(rq1, ignore_index=True), id_conds)
        write_table(rq1_df, folder / "rq1.csv")

    ab_df = pd.DataFrame()
    if fusion_ab:
        ab_df = _sort_condition_frame(pd.concat(fusion_ab, ignore_index=True), id_conds)
        write_table(ab_df, folder / "fusion_ablation.csv")

    plot_df = rq2_df[rq2_df.condition.eq("id_pooled")] if (rq2_df.condition == "id_pooled").any() else rq2_df
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    for name, group in plot_df.groupby("policy"):
        ax.scatter(group.mean_ms, 100 * group.accuracy, label=name)
    ax.set(xlabel="Online latency, batch 1 (ms/track)", ylabel="Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize="x-small", ncol=2)
    fig.savefig(folder / "accuracy_latency.png", dpi=150)
    plt.close(fig)

    _plot_pareto_fusion(folder)

    is_dir2_overall = ("always_both__mean" in set(tracks.policy.unique())) or (
        "confidence__mean" in set(tracks.policy.unique())
    )
    if is_dir2_overall:
        _write_dir2_summary(folder, status, protocol, ab_df, rq2_df)
    else:
        _write_legacy_summary(folder, status, rq1_df, rq2_df)


def _write_dir2_summary(folder, status, protocol, ab_df, rq2_df):
    text = [
        "# VOI-Defer (Zero-Cost Deferral + Uncertainty-Weighted Fusion)",
        "",
        status,
        "",
    ]

    if protocol and protocol.get("seeds"):
        text.extend([
            "## Siêu tham số khóa trên dev_cal",
            "",
            "| Seed | Primary Fusion | tau (conf_weighted) | tau (entropy_weighted) | Dung sai latency (ms) |",
            "|---:|---|---:|---:|---:|",
        ])
        for seed_key, info in sorted(protocol["seeds"].items(), key=lambda kv: int(kv[0])):
            taus = info.get("locked_taus", {})
            tol = info.get("latency_cal", {}).get("latency_tolerance_ms", np.nan)
            tol_str = f"{float(tol):.3f}" if np.isfinite(tol) else "-"
            text.append(
                f"| {seed_key} | {info.get('primary_fusion', '-')} | "
                f"{taus.get('conf_weighted', '-')} | {taus.get('entropy_weighted', '-')} | {tol_str} |"
            )
        text.append("")

    if not ab_df.empty:
        text.extend([
            "## Kiểm tra #1: Trần Fusion (Always Both — Mean vs Uncertainty-Weighted)",
            "",
            "| Seed | Điều kiện | Fusion Mode | Acc (%) | Δ vs Mean [CI 95%] (pp) | p_holm | Mean ms | Δ ms [CI 95%] |",
            "|---:|---|---|---:|---|---:|---:|---|",
        ])
        for r in ab_df.itertuples():
            p_h = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
            text.append(
                f"| {r.seed} | {r.condition} | {r.fusion_mode} (τ={r.fusion_tau:g}) | "
                f"{100.0 * r.accuracy:.2f} | {r.minus_mean_fusion_pp:+.2f} [{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}] | "
                f"{p_h} | {r.mean_ms:.3f} | {r.minus_mean_fusion_ms:+.3f} [{r.ci_low_ms:+.3f}, {r.ci_high_ms:+.3f}] |"
            )
        text.append("")

    text.extend([
        "## Kiểm tra #2: Định tuyến 0-chi-phí ở ngân sách 10% & Latency Online (vs Confidence + Mean)",
        "",
        "| Seed | Điều kiện | Policy | Defer (%) | Acc (%) | Ref Mean (%) | Δ pp [CI 95%] | p_holm | Mean ms | Δ ms [CI 95%] | Trong dung sai | Kết luận CI |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|---|---|---|",
    ])
    ref_name = "confidence__mean" if (rq2_df.policy == "confidence__mean").any() else "confidence"
    ref_lookup = rq2_df[rq2_df.policy.eq(ref_name)].set_index(["seed", "condition"])
    for r in rq2_df.itertuples():
        if str(r.policy).startswith("always_both__"):
            continue
        ref_acc = (
            100.0 * ref_lookup.loc[(r.seed, r.condition), "accuracy"]
            if (r.seed, r.condition) in ref_lookup.index else np.nan
        )
        p_h = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
        verdict = _ci_verdict_dir2(r.ci_low_pp, r.ci_high_pp) if np.isfinite(r.ci_low_pp) else "-"
        text.append(
            f"| {r.seed} | {r.condition} | {r.policy} | {100.0 * r.defer_rate:.1f} | "
            f"{100.0 * r.accuracy:.2f} | {ref_acc:.2f} | "
            f"{r.policy_minus_conf_pp:+.2f} [{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}] | {p_h} | "
            f"{r.mean_ms:.3f} | {r.policy_minus_conf_ms:+.3f} [{r.ci_low_ms:+.3f}, {r.ci_high_ms:+.3f}] | "
            f"{'có' if r.within_latency_tolerance else 'không'} | {verdict} |"
        )

    if not ab_df.empty:
        text.extend(["", "## Đánh giá nhanh Go / No-Go (theo seed)", ""])
        for seed in sorted(rq2_df.seed.unique()):
            ab_s = ab_df[ab_df.seed.eq(seed) & ab_df.fusion_mode.eq("entropy_weighted")].set_index("condition")
            bc = ab_s.loc["blur_clean", "minus_mean_fusion_pp"] if "blur_clean" in ab_s.index else np.nan
            cb = ab_s.loc["clean_blur", "minus_mean_fusion_pp"] if "clean_blur" in ab_s.index else np.nan
            cc = ab_s.loc["clean_clean", "minus_mean_fusion_pp"] if "clean_clean" in ab_s.index else np.nan
            bb = ab_s.loc["blur_blur", "minus_mean_fusion_pp"] if "blur_blur" in ab_s.index else np.nan

            c_ew = rq2_df[
                rq2_df.seed.eq(seed) & rq2_df.condition.eq("id_pooled") & rq2_df.policy.eq("confidence__entropy_weighted")
            ]
            if not c_ew.empty:
                row = c_ew.iloc[0]
                id_str = (
                    f"id_pooled={row.policy_minus_conf_pp:+.2f} pp "
                    f"[{row.ci_low_pp:+.2f}, {row.ci_high_pp:+.2f}], Δms={row.policy_minus_conf_ms:+.3f} ms"
                )
            else:
                id_str = "id_pooled=n/a"
            text.append(
                f"- **Seed {seed}**: Check #1 (`always_both entropy_weighted vs mean`): "
                f"`blur_clean={bc:+.2f} pp`, `clean_blur={cb:+.2f} pp`, `clean_clean={cc:+.2f} pp`, `blur_blur={bb:+.2f} pp` | "
                f"Check #2 (`confidence__entropy_weighted vs confidence__mean`): {id_str}."
            )

    (folder / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def _write_legacy_summary(folder, status, rq1_df, rq2_df):
    text = [
        "# VOI-Defer",
        "",
        status,
        "",
        "## RQ1: Chọn track đáng mua chất lượng (Gate vs Window ở cùng số lượt mua)",
        "",
        "| Seed | Điều kiện | Track | Bất đồng độc lập (v+/v-) | Δ điểm % [CI 95%] | p_holm | Δ utility [CI 95%] | Nhạy bỏ 1 track |",
        "|---:|---|---:|---|---|---:|---|---|",
    ]
    if not rq1_df.empty and (rq1_df.policy == "window").any():
        for r in rq1_df[rq1_df.policy.eq("window")].itertuples():
            p_h = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
            text.append(
                f"| {r.seed} | {r.condition} | {r.tracks} | "
                f"{r.independent_disagreement_tracks} ({r.n_v_pos}/{r.n_v_neg}) | "
                f"{r.gate_minus_policy_pp:.2f} [{r.ci_low_pp:.2f}, {r.ci_high_pp:.2f}] | {p_h} | "
                f"{r.gate_minus_policy_utility:.4f} [{r.utility_ci_low:.4f}, {r.utility_ci_high:.4f}] | "
                f"{'có' if r.leave_one_out_sign_sensitive else 'không'} |"
            )

    text.extend([
        "",
        "## RQ2: Độ chính xác và Latency thực tế (Gate RQ2 vs Confidence 10%)",
        "",
        "| Seed | Điều kiện | Track | Acc gate_rq2 (%) | Acc conf (%) | Δ điểm % [CI 95%] | p_holm | Δ ms [CI 95%] | Trong dung sai | Kết luận CI |",
        "|---:|---|---:|---:|---:|---|---:|---|---|---|",
    ])
    rq2_target = "gate_rq2" if (rq2_df.policy == "gate_rq2").any() else "gate"
    conf_lookup = rq2_df[rq2_df.policy.eq("confidence")].set_index(["seed", "condition"])
    for r in rq2_df[rq2_df.policy.eq(rq2_target)].itertuples():
        conf_acc = (100.0 * conf_lookup.loc[(r.seed, r.condition), "accuracy"]
                    if (r.seed, r.condition) in conf_lookup.index else np.nan)
        p_h = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
        verdict = _ci_verdict(r.ci_low_pp, r.ci_high_pp) if np.isfinite(r.ci_low_pp) else "-"
        text.append(
            f"| {r.seed} | {r.condition} | {r.tracks} | {100.0 * r.accuracy:.2f} | "
            f"{conf_acc:.2f} | {r.policy_minus_conf_pp:.2f} [{r.ci_low_pp:.2f}, {r.ci_high_pp:.2f}] | "
            f"{p_h} | {r.policy_minus_conf_ms:.3f} [{r.ci_low_ms:.3f}, {r.ci_high_ms:.3f}] | "
            f"{'có' if r.within_latency_tolerance else 'không'} | {verdict} |"
        )
    (folder / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def _two_sided_boot_p(boot_diffs: np.ndarray) -> float:
    if len(boot_diffs) == 0 or np.all(boot_diffs == 0.0):
        return 1.0
    p_le = float(np.mean(boot_diffs <= 0.0))
    p_ge = float(np.mean(boot_diffs >= 0.0))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def _resolve_domain_conditions(present_conds, id_conditions=None, ood_conditions=None):
    present = set(present_conds)
    id_list = (
        [c for c in CONDITIONS if c in present]
        if id_conditions is None
        else [c for c in id_conditions if c in present]
    )
    ood_list = (
        [c for c in OOD if c in present]
        if ood_conditions is None
        else [c for c in ood_conditions if c in present]
    )
    return id_list, ood_list


def paired_fixed_budget_bootstrap(
    eval_df: pd.DataFrame,
    budget: float = 0.10,
    fusion_mode: str = "mean",
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 17,
    id_conditions=None,
    ood_conditions=None,
    chunk_size: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired track-ID bootstrap re-ranking top-k within each draw using shared samples."""
    from .fixed_budget import (
        LOCKED_COMPARISONS,
        PRIMARY_ROUTERS,
        budget_k,
        rank_priorities,
        router_scores_frame0,
        select_topk_mask,
    )

    if eval_df.empty:
        raise ValueError("eval_df is empty; cannot run paired bootstrap")
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")

    work = eval_df.copy()
    if "seed" not in work.columns:
        work["seed"] = 0
    if "condition" not in work.columns:
        work["condition"] = "clean_clean"

    seeds = sorted(int(s) for s in work["seed"].unique())
    present_conds = sorted(str(c) for c in work["condition"].unique())
    id_conds, ood_conds = _resolve_domain_conditions(present_conds, id_conditions, ood_conditions)

    canonical_ids = np.sort(work["track_id"].unique())
    n_tracks = len(canonical_ids)
    k = budget_k(n_tracks, float(budget))
    pf_col = f"pf_{fusion_mode}" if f"pf_{fusion_mode}" in work.columns else "pf"

    block_data = {}
    orig_acc = {}
    boot_acc = {}

    for seed in seeds:
        for cond in present_conds:
            blk = work[(work["seed"] == seed) & (work["condition"] == cond)]
            if len(blk) != n_tracks or blk["track_id"].duplicated().any():
                raise ValueError(f"Expected {n_tracks} unique tracks in ({seed}, {cond}), got {len(blk)}")
            blk = blk.set_index("track_id").reindex(canonical_ids).reset_index()
            if blk["class_id"].isna().any():
                raise ValueError(f"Missing track_ids in ({seed}, {cond})")

            y = blk["class_id"].to_numpy(dtype=np.int64)
            p0 = blk["p0"].to_numpy(dtype=np.int64)
            pf = blk[pf_col].to_numpy(dtype=np.int64)
            p0_correct = (p0 == y).astype(np.float64)
            gain = (pf == y).astype(np.float64) - p0_correct
            scores = router_scores_frame0(blk, fusion_mode=fusion_mode)

            prios = {}
            for r_key in PRIMARY_ROUTERS:
                prios[r_key] = rank_priorities(scores[r_key], canonical_ids)
                mask = select_topk_mask(scores[r_key], canonical_ids, k)
                orig_acc[(seed, cond, r_key)] = float(p0_correct.mean() + gain[mask].sum() / float(n_tracks))
                boot_acc[(seed, cond, r_key)] = np.empty(int(n_bootstrap), dtype=np.float64)
            block_data[(seed, cond)] = (p0_correct, gain, prios)

    rng = np.random.default_rng(int(bootstrap_seed))
    done = 0
    step = max(1, int(chunk_size))
    while done < int(n_bootstrap):
        c_len = min(step, int(n_bootstrap) - done)
        idx = rng.integers(0, n_tracks, size=(c_len, n_tracks))
        for (seed, cond), (p0_correct, gain, prios) in block_data.items():
            p0_sum = p0_correct[idx].sum(axis=1)
            if k == 0:
                acc_base = p0_sum / float(n_tracks)
                for r_key in PRIMARY_ROUTERS:
                    boot_acc[(seed, cond, r_key)][done:done + c_len] = acc_base
            elif k == n_tracks:
                acc_both = (p0_sum + gain[idx].sum(axis=1)) / float(n_tracks)
                for r_key in PRIMARY_ROUTERS:
                    boot_acc[(seed, cond, r_key)][done:done + c_len] = acc_both
            else:
                gain_b = gain[idx]
                for r_key in PRIMARY_ROUTERS:
                    prio_b = prios[r_key][idx]
                    top_pos = np.argpartition(prio_b, k - 1, axis=1)[:, :k]
                    sel_gain = np.take_along_axis(gain_b, top_pos, axis=1).sum(axis=1)
                    boot_acc[(seed, cond, r_key)][done:done + c_len] = (p0_sum + sel_gain) / float(n_tracks)
        done += c_len

    summary_rows = []
    detail_rows = []

    domains = []
    if id_conds:
        domains.append(("ID", "primary", id_conds))
    if ood_conds:
        domains.append(("OOD", "ood_check", ood_conds))

    for domain_name, role, cond_list in domains:
        for r_a, r_b, comp_label in LOCKED_COMPARISONS:
            orig_seed_diffs = []
            boot_seed_diffs = []
            for seed in seeds:
                orig_a_s = float(np.mean([orig_acc[(seed, c, r_a)] for c in cond_list]))
                orig_b_s = float(np.mean([orig_acc[(seed, c, r_b)] for c in cond_list]))
                boot_a_s = np.mean([boot_acc[(seed, c, r_a)] for c in cond_list], axis=0)
                boot_b_s = np.mean([boot_acc[(seed, c, r_b)] for c in cond_list], axis=0)
                diff_orig_s = 100.0 * (orig_a_s - orig_b_s)
                diff_boot_s = 100.0 * (boot_a_s - boot_b_s)
                orig_seed_diffs.append(diff_orig_s)
                boot_seed_diffs.append(diff_boot_s)

                lo_s, hi_s = np.quantile(diff_boot_s, [0.025, 0.975])
                detail_rows.append({
                    "scope": "seed_domain",
                    "seed": int(seed),
                    "domain": domain_name,
                    "condition": f"{domain_name.lower()}_pooled",
                    "comparison": comp_label,
                    "router_a": r_a,
                    "router_b": r_b,
                    "diff_pp": float(diff_orig_s),
                    "ci_low_pp": float(lo_s),
                    "ci_high_pp": float(hi_s),
                    "boot_mean_pp": float(np.mean(diff_boot_s)),
                    "boot_se_pp": float(np.std(diff_boot_s, ddof=1)) if len(diff_boot_s) > 1 else 0.0,
                    "p_value": _two_sided_boot_p(diff_boot_s),
                    "n_tracks": int(n_tracks),
                    "k": int(k),
                    "n_bootstrap": int(n_bootstrap),
                })

                for c in cond_list:
                    d_orig_c = 100.0 * (orig_acc[(seed, c, r_a)] - orig_acc[(seed, c, r_b)])
                    d_boot_c = 100.0 * (boot_acc[(seed, c, r_a)] - boot_acc[(seed, c, r_b)])
                    lo_c, hi_c = np.quantile(d_boot_c, [0.025, 0.975])
                    detail_rows.append({
                        "scope": "seed_condition",
                        "seed": int(seed),
                        "domain": domain_name,
                        "condition": c,
                        "comparison": comp_label,
                        "router_a": r_a,
                        "router_b": r_b,
                        "diff_pp": float(d_orig_c),
                        "ci_low_pp": float(lo_c),
                        "ci_high_pp": float(hi_c),
                        "boot_mean_pp": float(np.mean(d_boot_c)),
                        "boot_se_pp": float(np.std(d_boot_c, ddof=1)) if len(d_boot_c) > 1 else 0.0,
                        "p_value": _two_sided_boot_p(d_boot_c),
                        "n_tracks": int(n_tracks),
                        "k": int(k),
                        "n_bootstrap": int(n_bootstrap),
                    })

            overall_orig = float(np.mean(orig_seed_diffs))
            overall_boot = np.mean(boot_seed_diffs, axis=0)
            lo, hi = np.quantile(overall_boot, [0.025, 0.975])
            summary_rows.append({
                "domain": domain_name,
                "role": role,
                "comparison": comp_label,
                "label": f"{comp_label} ({domain_name})",
                "router_a": r_a,
                "router_b": r_b,
                "diff_pp": overall_orig,
                "ci_low_pp": float(lo),
                "ci_high_pp": float(hi),
                "boot_mean_pp": float(np.mean(overall_boot)),
                "boot_se_pp": float(np.std(overall_boot, ddof=1)) if len(overall_boot) > 1 else 0.0,
                "p_value": _two_sided_boot_p(overall_boot),
                "n_tracks": int(n_tracks),
                "k": int(k),
                "n_seeds": len(seeds),
                "n_conditions": len(cond_list),
                "n_bootstrap": int(n_bootstrap),
                "fusion_mode": str(fusion_mode),
                "ci_type": "conditional_on_backbones",
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def build_table1_fixed_budget(
    fixed_df: pd.DataFrame,
    budget: float = 0.10,
    id_conditions=None,
    ood_conditions=None,
) -> pd.DataFrame:
    """Build Paper Table 1: 5 routers x (ID, OOD) mean +/- sample SD (%) at exact top-k."""
    from .fixed_budget import TABLE1_LABELS, TABLE1_ROWS

    if fixed_df.empty:
        return pd.DataFrame()
    sub = fixed_df[np.isclose(fixed_df["budget"].astype(float), float(budget))].copy()
    if sub.empty:
        raise ValueError(f"No fixed-budget rows found for budget={budget}")

    id_conds, ood_conds = _resolve_domain_conditions(
        sub["condition"].unique(), id_conditions, ood_conditions
    )
    k_val = int(sub["k"].iloc[0])
    n_tracks = int(sub["n_tracks"].iloc[0])
    n_seeds = int(sub["seed"].nunique())
    fusion_mode = str(sub["fusion_mode"].iloc[0]) if "fusion_mode" in sub.columns else "mean"

    def _domain_stats(router_key: str, cond_list: list[str]):
        if not cond_list:
            return np.nan, np.nan, "—"
        r_df = sub[(sub["router"] == router_key) & (sub["condition"].isin(cond_list))]
        if r_df.empty:
            return np.nan, np.nan, "—"
        per_seed = 100.0 * r_df.groupby("seed", sort=True)["accuracy"].mean()
        mean_val = float(per_seed.mean())
        if len(per_seed) > 1:
            sd_val = float(per_seed.std(ddof=1))
            cell = f"{mean_val:.2f} ± {sd_val:.2f}"
        else:
            sd_val = np.nan
            cell = f"{mean_val:.2f} (1 seed)"
        return mean_val, sd_val, cell

    rows = []
    for r_key in TABLE1_ROWS:
        id_mean, id_sd, id_cell = _domain_stats(r_key, id_conds)
        ood_mean, ood_sd, ood_cell = _domain_stats(r_key, ood_conds)
        rows.append({
            "Router": TABLE1_LABELS[r_key],
            "ID": id_cell,
            "OOD": ood_cell,
            "router_key": r_key,
            "id_mean_pct": id_mean,
            "id_sd_pct": id_sd,
            "ood_mean_pct": ood_mean,
            "ood_sd_pct": ood_sd,
            "k": k_val,
            "n_tracks": n_tracks,
            "n_seeds": n_seeds,
            "fusion_mode": fusion_mode,
        })
    return pd.DataFrame(rows)


def build_table2_online_cost(
    online_df: pd.DataFrame,
    id_conditions=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Paper Table 2: 6 policies on ID online T4 cost (acc, % exit F0, CNN passes, mean/p95 ms)."""
    from .fixed_budget import TABLE2_LABELS, TABLE2_POLICIES

    if online_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    id_conds, _ = _resolve_domain_conditions(online_df["condition"].unique(), id_conditions, [])
    sub = online_df[online_df["condition"].isin(id_conds) & online_df["policy"].isin(TABLE2_POLICIES)].copy()
    if sub.empty:
        raise ValueError("No matching ID online rows for Table 2 policies")

    by_seed_rows = []
    for (seed, pol), blk in sub.groupby(["seed", "policy"], sort=True):
        router_name = str(blk["router"].iloc[0]) if "router" in blk.columns else str(pol).split("__")[0]
        if router_name in ("frame15", "always_both"):
            pct_f0 = 0.0
        elif router_name == "frame0":
            pct_f0 = 100.0
        else:
            pct_f0 = 100.0 * float((~blk["defer"].astype(bool)).mean())

        if router_name in ("frame0", "frame15"):
            cnn_passes = 1.0
        elif router_name == "always_both":
            cnn_passes = 2.0
        else:
            cnn_passes = 1.0 + float(blk["n_read15"].astype(float).mean())

        lat_sources = (
            ",".join(sorted(set(blk["latency_source"].astype(str))))
            if "latency_source" in blk.columns
            else "measured"
        )
        by_seed_rows.append({
            "seed": int(seed),
            "policy_key": pol,
            "Policy": TABLE2_LABELS.get(pol, pol),
            "router": router_name,
            "rows": int(len(blk)),
            "accuracy_pct": 100.0 * float(blk["correct"].astype(float).mean()),
            "pct_exit_f0": pct_f0,
            "cnn_passes_per_track": cnn_passes,
            "mean_ms": float(blk["latency_ms"].astype(float).mean()),
            "p50_ms": float(blk["latency_ms"].astype(float).median()),
            "p95_ms": float(blk["latency_ms"].astype(float).quantile(0.95)),
            "latency_source": lat_sources,
        })

    by_seed_df = pd.DataFrame(by_seed_rows)
    table2_rows = []
    for pol in TABLE2_POLICIES:
        p_df = by_seed_df[by_seed_df["policy_key"] == pol]
        if p_df.empty:
            continue
        n_seeds = int(len(p_df))
        acc_sd = float(p_df["accuracy_pct"].std(ddof=1)) if n_seeds > 1 else np.nan
        mean_sd = float(p_df["mean_ms"].std(ddof=1)) if n_seeds > 1 else np.nan
        p95_sd = float(p_df["p95_ms"].std(ddof=1)) if n_seeds > 1 else np.nan
        sources = ",".join(sorted(set(",".join(p_df["latency_source"]).split(","))))
        table2_rows.append({
            "Policy": TABLE2_LABELS[pol],
            "Accuracy (%)": round(float(p_df["accuracy_pct"].mean()), 2),
            "% trả ở F0": round(float(p_df["pct_exit_f0"].mean()), 2),
            "Số lượt CNN/biển": round(float(p_df["cnn_passes_per_track"].mean()), 4),
            "Mean (ms)": round(float(p_df["mean_ms"].mean()), 3),
            "P95 (ms)": round(float(p_df["p95_ms"].mean()), 3),
            "policy_key": pol,
            "n_seeds": n_seeds,
            "accuracy_sd_pct": acc_sd,
            "mean_ms_sd": mean_sd,
            "p95_ms_sd": p95_sd,
            "latency_source": sources,
        })
    return pd.DataFrame(table2_rows), by_seed_df


def plot_figure1_paired_diff(summary_df: pd.DataFrame, out_path, title: str | None = None):
    """Plot Figure 1: point estimates + 95% paired CI for Margin-Confidence and Ridge-Margin."""
    if summary_df.empty:
        raise ValueError("summary_df is empty; cannot plot Figure 1")

    plot_df = summary_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.72 * len(plot_df) + 1.2)), layout="constrained")
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)

    y_pos = np.arange(len(plot_df), dtype=float)
    domain_styles = {
        "ID": ("#1f77b4", "o"),
        "OOD": ("#d95f02", "s"),
    }

    all_vals = []
    for idx, row in plot_df.iterrows():
        color, marker = domain_styles.get(str(row["domain"]), ("#333333", "o"))
        est = float(row["diff_pp"])
        lo = float(row["ci_low_pp"])
        hi = float(row["ci_high_pp"])
        all_vals.extend([lo, hi, est, 0.0])
        ax.errorbar(
            est,
            y_pos[idx],
            xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4.5,
            markersize=7.0,
            zorder=3,
        )

    domains_in_plot = plot_df["domain"].tolist()
    for idx in range(len(domains_in_plot) - 1):
        if domains_in_plot[idx] != domains_in_plot[idx + 1]:
            ax.axhline(idx + 0.5, color="#cccccc", linestyle=":", linewidth=1.0, zorder=0)

    span = max(0.5, max(all_vals) - min(all_vals))
    pad = 0.28 * span
    ax.set_xlim(min(all_vals) - 0.15 * span, max(all_vals) + pad * 1.45)
    for idx, row in plot_df.iterrows():
        est = float(row["diff_pp"])
        lo = float(row["ci_low_pp"])
        hi = float(row["ci_high_pp"])
        ax.text(
            hi + 0.04 * span,
            y_pos[idx],
            f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}] pp",
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["label"].tolist(), fontsize=10)
    ax.set_xlabel("Chênh lệch accuracy (điểm phần trăm)", fontsize=10)
    ax.set_title(title or "Hình 1. Chênh lệch accuracy ghép cặp (bootstrap 95% CI theo track)", fontsize=11)
    ax.grid(axis="x", alpha=0.25)

    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def write_paper_summary(folder, table1_df: pd.DataFrame, table2_df: pd.DataFrame, diff_df: pd.DataFrame, meta: dict):
    """Write concise paper_summary.md containing strictly Table 1, Table 2, and Figure 1."""
    k_val = int(table1_df["k"].iloc[0]) if not table1_df.empty else 0
    n_tracks = int(table1_df["n_tracks"].iloc[0]) if not table1_df.empty else 0
    n_seeds = int(table1_df["n_seeds"].iloc[0]) if not table1_df.empty else 0
    n_boot = int(meta.get("bootstrap_samples", 10000))
    run_mode = meta.get("run_mode", "full")
    eval_role = meta.get("eval_role", "exploratory")
    base_sha = meta.get("baseline_git_sha", "")
    bench_sha = meta.get("benchmark_git_sha", "")
    seeds_str = ", ".join(str(s) for s in meta.get("seeds", []))

    lines = [
        "# Kết quả benchmark GTSRB",
        "",
        f"- Chế độ: `{run_mode}` | Trạng thái split: `{eval_role}` | Seed: `{seeds_str}`",
        f"- Commit mốc cũ: `{base_sha}` | Commit code benchmark mới: `{bench_sha}`",
        "",
        "## Bảng 1. Accuracy ở đúng 26 lượt",
        "",
        "| Router | ID (%) | OOD (%) |",
        "|---|---:|---:|",
    ]
    for r in table1_df.itertuples():
        lines.append(f"| {r.Router} | {r.ID} | {r.OOD} |")
    lines.extend([
        "",
        f"*Chú thích Bảng 1*: Mean Fusion, ngân sách cố định `k = {k_val}` / `N = {n_tracks}` track "
        f"({100.0 * k_val / max(1, n_tracks):.1f}%), trung bình ± SD mẫu qua {n_seeds} seed. "
        f"Trạng thái đánh giá: `{eval_role}`.",
        "",
        "## Bảng 2. Chi phí online trên T4",
        "",
        "| Policy | Accuracy (%) | % trả ở F0 | Số lượt CNN/biển | Mean (ms) | P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in table2_df.itertuples(index=False):
        lines.append(
            f"| {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.4f} | {r[4]:.3f} | {r[5]:.3f} |"
        )
    lines.extend([
        "",
        f"*Chú thích Bảng 2*: Đo trên ID với Mean Fusion, batch size = 1, tổng hợp bằng trung bình đều qua các điều kiện ID và {n_seeds} seed. "
        "Độ trễ phần cứng đo từ khi xử lý ảnh; thời gian chờ vật lý giữa hai khung hình cần timestamp thực tế.",
        "",
        "## Hình 1. Chênh lệch accuracy ghép cặp",
        "",
        "| Phép so sánh | Ước lượng (pp) | CI 95% (pp) | Vai trò |",
        "|---|---:|---|---|",
    ])
    for r in diff_df.itertuples():
        lines.append(
            f"| {r.label} | {r.diff_pp:+.2f} | [{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}] | {r.role} |"
        )
    lines.extend([
        "",
        "![Hình 1](figure1_paired_diff.png)",
        "",
        f"*Chú thích Hình 1*: {n_boot:,} mẫu bootstrap ghép cặp theo track ID (dùng chung mẫu cho mọi policy, seed và điều kiện, "
        "xếp hạng lại top-k trong từng mẫu); CI 95% có điều kiện trên các backbone đã huấn luyện. "
        "ID là phép so chính; OOD kiểm tra khi đổi sang motion blur.",
    ])
    out_file = folder / "paper_summary.md"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def paired_oof_bootstrap(
    oof_df: pd.DataFrame,
    contrasts: list[tuple[str, str, str, str]],
    condition: str = "clean_clean",
    budget: float = 0.10,
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 17,
    group_col: str = "fold",
    practical_margin_pp: float = 1.0,
    chunk_size: int = 500,
) -> pd.DataFrame:
    """Stratified-by-fold paired track bootstrap pooled by track count.

    Each contrast is (router_a, router_b, label, family).
    Primary CI keeps the original top-k decisions fixed; sensitivity CI re-ranks top-k in each bootstrap sample.
    """
    from .fixed_budget import budget_k, proposal_router_scores, rank_priorities, select_topk_mask

    sub = oof_df[oof_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        raise ValueError(f"No rows for condition={condition!r} in paired_oof_bootstrap")
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")
    if group_col not in sub.columns:
        sub[group_col] = 0

    needed_routers = sorted({r for r_a, r_b, _, _ in contrasts for r in (r_a, r_b)})
    fold_ids = sorted(int(f) for f in sub[group_col].unique())

    fold_cache = {}
    total_n = 0
    for f in fold_ids:
        blk = sub[sub[group_col] == f].sort_values("track_id").reset_index(drop=True)
        if blk["track_id"].duplicated().any():
            raise ValueError(f"Duplicate track_id in {group_col}={f}, condition={condition}")
        n_f = len(blk)
        k_f = budget_k(n_f, float(budget))
        ids = blk["track_id"].to_numpy()
        tie_keys = blk["tie_break_key"].astype(str).to_numpy() if "tie_break_key" in blk.columns else None
        y = blk["class_id"].to_numpy(dtype=np.int64)
        p0 = blk["p0"].to_numpy(dtype=np.int64)
        pf = blk["pf"].to_numpy(dtype=np.int64)
        p0_ok = (p0 == y).astype(np.float64)
        gain = (pf == y).astype(np.float64) - p0_ok
        scores = proposal_router_scores(blk, router_keys=needed_routers)

        masks = {}
        correct_vecs = {}
        prios = {}
        for r_key in needed_routers:
            m = select_topk_mask(scores[r_key], ids, k_f, tie_keys=tie_keys)
            masks[r_key] = m
            correct_vecs[r_key] = np.where(m, p0_ok + gain, p0_ok)
            prios[r_key] = rank_priorities(scores[r_key], ids, tie_keys=tie_keys)

        fold_cache[f] = {
            "n": n_f,
            "k": k_f,
            "p0_ok": p0_ok,
            "gain": gain,
            "masks": masks,
            "correct_vecs": correct_vecs,
            "prios": prios,
        }
        total_n += n_f

    boot_fixed = {c: np.empty(int(n_bootstrap), dtype=np.float64) for c in contrasts}
    boot_rerank = {c: np.empty(int(n_bootstrap), dtype=np.float64) for c in contrasts}

    rng = np.random.default_rng(int(bootstrap_seed))
    done = 0
    step = max(1, int(chunk_size))
    while done < int(n_bootstrap):
        c_len = min(step, int(n_bootstrap) - done)
        sum_fixed = {c: np.zeros(c_len, dtype=np.float64) for c in contrasts}
        sum_rerank = {c: np.zeros(c_len, dtype=np.float64) for c in contrasts}

        for f in fold_ids:
            fc = fold_cache[f]
            n_f = fc["n"]
            k_f = fc["k"]
            idx = rng.integers(0, n_f, size=(c_len, n_f))
            gain_b = fc["gain"][idx]
            rerank_sel_gain = {}
            for r_key in needed_routers:
                if k_f == 0:
                    rerank_sel_gain[r_key] = np.zeros(c_len, dtype=np.float64)
                elif k_f == n_f:
                    rerank_sel_gain[r_key] = gain_b.sum(axis=1)
                else:
                    prio_b = fc["prios"][r_key][idx]
                    top_pos = np.argpartition(prio_b, k_f - 1, axis=1)[:, :k_f]
                    rerank_sel_gain[r_key] = np.take_along_axis(gain_b, top_pos, axis=1).sum(axis=1)

            for c in contrasts:
                r_a, r_b, _, _ = c
                diff_f = fc["correct_vecs"][r_a][idx] - fc["correct_vecs"][r_b][idx]
                sum_fixed[c] += diff_f.sum(axis=1)
                sum_rerank[c] += rerank_sel_gain[r_a] - rerank_sel_gain[r_b]

        for c in contrasts:
            boot_fixed[c][done:done + c_len] = 100.0 * sum_fixed[c] / float(total_n)
            boot_rerank[c][done:done + c_len] = 100.0 * sum_rerank[c] / float(total_n)
        done += c_len

    rows = []
    for c in contrasts:
        r_a, r_b, label, family = c
        tot_a = sum(int(fold_cache[f]["correct_vecs"][r_a].sum()) for f in fold_ids)
        tot_b = sum(int(fold_cache[f]["correct_vecs"][r_b].sum()) for f in fold_ids)
        diff_pp = 100.0 * float(tot_a - tot_b) / float(total_n)

        n_only_a_ok = 0
        n_only_b_ok = 0
        fold_diffs = {}
        for f in fold_ids:
            ca = fold_cache[f]["correct_vecs"][r_a] > 0.5
            cb = fold_cache[f]["correct_vecs"][r_b] > 0.5
            n_only_a_ok += int(np.sum(ca & (~cb)))
            n_only_b_ok += int(np.sum((~ca) & cb))
            fold_diffs[f"fold_{f}_diff_pp"] = 100.0 * float(ca.mean() - cb.mean())

        b_fix = boot_fixed[c]
        b_rr = boot_rerank[c]
        lo, hi = np.quantile(b_fix, [0.025, 0.975])
        rr_lo, rr_hi = np.quantile(b_rr, [0.025, 0.975])
        p_val = _two_sided_boot_p(b_fix)
        rr_p_val = _two_sided_boot_p(b_rr)

        row = {
            "condition": str(condition),
            "budget": float(budget),
            "comparison": f"{r_a}_vs_{r_b}",
            "label": str(label),
            "family": str(family),
            "router_a": str(r_a),
            "router_b": str(r_b),
            "n_tracks": int(total_n),
            "n_folds": int(len(fold_ids)),
            "n_only_a_correct": int(n_only_a_ok),
            "n_only_b_correct": int(n_only_b_ok),
            "diff_pp": float(diff_pp),
            "ci_low_pp": float(lo),
            "ci_high_pp": float(hi),
            "p_value": float(p_val),
            "p_holm": np.nan,
            "rerank_ci_low_pp": float(rr_lo),
            "rerank_ci_high_pp": float(rr_hi),
            "rerank_p_value": float(rr_p_val),
            "h1_supported": bool(lo > 0.0),
            "meets_practical_1pp": bool(lo >= float(practical_margin_pp)),
            "n_bootstrap": int(n_bootstrap),
            **fold_diffs,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    for fam, grp in df.groupby("family", sort=False):
        if fam == "primary" or len(grp) <= 1:
            continue
        adj = holm_bonferroni(grp["p_value"].to_numpy(dtype=float))
        df.loc[grp.index, "p_holm"] = adj
    return df


def paired_rq2_oracle_bootstrap(
    oof_df: pd.DataFrame,
    condition_pairs=(("clean_clean", "clean_blur"), ("blur_clean", "blur_blur")),
    routers=("confidence", "margin", "g0", "g1_roi"),
    budget: float = 0.10,
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 17,
    group_col: str = "fold",
    chunk_size: int = 500,
) -> pd.DataFrame:
    """Paired stratified-by-fold bootstrap for RQ2 Dual-Oracle bounds, re-selecting Oracles in every draw."""
    from .fixed_budget import budget_k, proposal_router_scores, rank_priorities, select_topk_mask

    work = oof_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0
    fold_ids = sorted(int(f) for f in work[group_col].unique())
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")

    out_rows = []
    for cond_a, cond_b in condition_pairs:
        pair_label = f"{cond_a} <-> {cond_b}"
        fold_data = {}
        total_n = 0
        for f in fold_ids:
            blk_a = work[(work[group_col] == f) & (work["condition"] == cond_a)].sort_values("track_id").reset_index(drop=True)
            blk_b = work[(work[group_col] == f) & (work["condition"] == cond_b)].sort_values("track_id").reset_index(drop=True)
            if blk_a.empty or blk_b.empty:
                raise ValueError(f"Missing rows in {group_col}={f} for RQ2 pair {pair_label}")
            if not np.array_equal(blk_a["track_id"].to_numpy(), blk_b["track_id"].to_numpy()):
                raise ValueError(f"Mismatched track_id in {group_col}={f} for RQ2 pair {pair_label}")
            n_f = len(blk_a)
            k_f = budget_k(n_f, float(budget))
            ids = blk_a["track_id"].to_numpy()
            tie_keys = blk_a["tie_break_key"].astype(str).to_numpy() if "tie_break_key" in blk_a.columns else None
            y = blk_a["class_id"].to_numpy(dtype=np.int64)
            p0_ok = (blk_a["p0"].to_numpy(dtype=np.int64) == y).astype(np.float64)
            g_a = (blk_a["pf"].to_numpy(dtype=np.int64) == y).astype(np.float64) - p0_ok
            g_b = (blk_b["pf"].to_numpy(dtype=np.int64) == y).astype(np.float64) - p0_ok
            g_avg = 0.5 * (g_a + g_b)

            scores_a = proposal_router_scores(blk_a, router_keys=routers)
            r_correct_avg = {}
            for r_key in routers:
                m_r = select_topk_mask(scores_a[r_key], ids, k_f, tie_keys=tie_keys)
                c_a = np.where(m_r, p0_ok + g_a, p0_ok)
                c_b = np.where(m_r, p0_ok + g_b, p0_ok)
                r_correct_avg[r_key] = 0.5 * (c_a + c_b)

            # Tie-aware priorities for Oracle re-selection inside bootstrap draws.
            prio_sep_a = rank_priorities(g_a, ids, tie_keys=tie_keys)
            prio_sep_b = rank_priorities(g_b, ids, tie_keys=tie_keys)
            prio_shr = rank_priorities(g_avg, ids, tie_keys=tie_keys)
            m_sep_a = select_topk_mask(g_a, ids, k_f, tie_keys=tie_keys)
            m_sep_b = select_topk_mask(g_b, ids, k_f, tie_keys=tie_keys)
            m_shr = select_topk_mask(g_avg, ids, k_f, tie_keys=tie_keys)

            fold_data[f] = {
                "n": n_f,
                "k": k_f,
                "p0_ok": p0_ok,
                "g_a": g_a,
                "g_b": g_b,
                "g_avg": g_avg,
                "prio_sep_a": prio_sep_a,
                "prio_sep_b": prio_sep_b,
                "prio_shr": prio_shr,
                "orig_sep_sum": 0.5 * (np.where(m_sep_a, p0_ok + g_a, p0_ok).sum() + np.where(m_sep_b, p0_ok + g_b, p0_ok).sum()),
                "orig_shr_sum": 0.5 * (np.where(m_shr, p0_ok + g_a, p0_ok).sum() + np.where(m_shr, p0_ok + g_b, p0_ok).sum()),
                "r_correct_avg": r_correct_avg,
            }
            total_n += n_f

        boot_sep = np.empty(int(n_bootstrap), dtype=np.float64)
        boot_shr = np.empty(int(n_bootstrap), dtype=np.float64)
        boot_r = {r: np.empty(int(n_bootstrap), dtype=np.float64) for r in routers}

        rng = np.random.default_rng(int(bootstrap_seed))
        done = 0
        step = max(1, int(chunk_size))
        while done < int(n_bootstrap):
            c_len = min(step, int(n_bootstrap) - done)
            sum_sep = np.zeros(c_len, dtype=np.float64)
            sum_shr = np.zeros(c_len, dtype=np.float64)
            sum_r = {r: np.zeros(c_len, dtype=np.float64) for r in routers}

            for f in fold_ids:
                fd = fold_data[f]
                n_f = fd["n"]
                k_f = fd["k"]
                idx = rng.integers(0, n_f, size=(c_len, n_f))
                p0_sum = fd["p0_ok"][idx].sum(axis=1)
                ga_b = fd["g_a"][idx]
                gb_b = fd["g_b"][idx]
                gavg_b = fd["g_avg"][idx]

                if k_f == 0:
                    sum_sep += p0_sum
                    sum_shr += p0_sum
                elif k_f == n_f:
                    sum_sep += p0_sum + gavg_b.sum(axis=1)
                    sum_shr += p0_sum + gavg_b.sum(axis=1)
                else:
                    pos_a = np.argpartition(fd["prio_sep_a"][idx], k_f - 1, axis=1)[:, :k_f]
                    pos_b = np.argpartition(fd["prio_sep_b"][idx], k_f - 1, axis=1)[:, :k_f]
                    pos_s = np.argpartition(fd["prio_shr"][idx], k_f - 1, axis=1)[:, :k_f]
                    gain_sep = 0.5 * (
                        np.take_along_axis(ga_b, pos_a, axis=1).sum(axis=1)
                        + np.take_along_axis(gb_b, pos_b, axis=1).sum(axis=1)
                    )
                    gain_shr = np.take_along_axis(gavg_b, pos_s, axis=1).sum(axis=1)
                    sum_sep += p0_sum + gain_sep
                    sum_shr += p0_sum + gain_shr

                for r_key in routers:
                    sum_r[r_key] += fd["r_correct_avg"][r_key][idx].sum(axis=1)

            boot_sep[done:done + c_len] = 100.0 * sum_sep / float(total_n)
            boot_shr[done:done + c_len] = 100.0 * sum_shr / float(total_n)
            for r_key in routers:
                boot_r[r_key][done:done + c_len] = 100.0 * sum_r[r_key] / float(total_n)
            done += c_len

        orig_sep_pct = 100.0 * sum(fold_data[f]["orig_sep_sum"] for f in fold_ids) / float(total_n)
        orig_shr_pct = 100.0 * sum(fold_data[f]["orig_shr_sum"] for f in fold_ids) / float(total_n)
        gap_shr_sep = orig_sep_pct - orig_shr_pct
        b_gap_shr_sep = boot_sep - boot_shr
        ss_lo, ss_hi = np.quantile(b_gap_shr_sep, [0.025, 0.975])
        sep_lo, sep_hi = np.quantile(boot_sep, [0.025, 0.975])
        shr_lo, shr_hi = np.quantile(boot_shr, [0.025, 0.975])

        for r_key in routers:
            orig_r_pct = 100.0 * sum(float(fold_data[f]["r_correct_avg"][r_key].sum()) for f in fold_ids) / float(total_n)
            gap_r_shr = orig_shr_pct - orig_r_pct
            b_gap_r_shr = boot_shr - boot_r[r_key]
            rs_lo, rs_hi = np.quantile(b_gap_r_shr, [0.025, 0.975])
            r_lo, r_hi = np.quantile(boot_r[r_key], [0.025, 0.975])
            out_rows.append({
                "pair": pair_label,
                "cond_a": cond_a,
                "cond_b": cond_b,
                "router": r_key,
                "n_tracks": int(total_n),
                "acc_router_pct": float(orig_r_pct),
                "acc_router_ci_low": float(r_lo),
                "acc_router_ci_high": float(r_hi),
                "acc_oracle_shared_pct": float(orig_shr_pct),
                "acc_oracle_shared_ci_low": float(shr_lo),
                "acc_oracle_shared_ci_high": float(shr_hi),
                "acc_oracle_separate_pct": float(orig_sep_pct),
                "acc_oracle_separate_ci_low": float(sep_lo),
                "acc_oracle_separate_ci_high": float(sep_hi),
                "gap_router_to_shared_pp": float(gap_r_shr),
                "gap_router_to_shared_ci_low": float(rs_lo),
                "gap_router_to_shared_ci_high": float(rs_hi),
                "gap_shared_to_separate_pp": float(gap_shr_sep),
                "gap_shared_to_separate_ci_low": float(ss_lo),
                "gap_shared_to_separate_ci_high": float(ss_hi),
                "n_bootstrap": int(n_bootstrap),
            })

    return pd.DataFrame(out_rows)


def summarize_rq3_online(online_df: pd.DataFrame, group_col: str = "fold") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize RQ3 online replay: timely accuracy at Milestone 0 & 15, quota, CNN passes, and ms."""
    from .routers import PROPOSAL_DISPLAY_LABELS

    if online_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    work = online_df.copy()
    if group_col not in work.columns:
        work[group_col] = 0

    def _agg_block(blk: pd.DataFrame, pol: str, cond: str, fold_val=None) -> dict:
        router_name = str(blk["router"].iloc[0]) if "router" in blk.columns else str(pol).split("__")[0]
        correct = blk["correct"].astype(bool).to_numpy()
        defer = blk["defer"].astype(bool).to_numpy()
        if router_name in ("frame15", "always_both"):
            early_exit = np.zeros(len(blk), dtype=bool)
        elif router_name == "frame0":
            early_exit = np.ones(len(blk), dtype=bool)
        else:
            early_exit = ~defer

        if "n_cnn_passes" in blk.columns:
            cnn_passes = float(blk["n_cnn_passes"].astype(float).mean())
        elif router_name in ("frame0", "frame15"):
            cnn_passes = 1.0
        elif router_name == "always_both":
            cnn_passes = 2.0
        else:
            cnn_passes = float(np.mean(1.0 + defer.astype(float)))

        timely_m0 = 100.0 * float(np.mean(early_exit & correct))
        timely_m15 = 100.0 * float(np.mean(correct))
        lat = blk["latency_ms"].astype(float)
        rec = {
            "condition": str(cond),
            "policy": str(pol),
            "router": router_name,
            "label": PROPOSAL_DISPLAY_LABELS.get(router_name, str(pol)),
            "n_tracks": int(len(blk)),
            "timely_acc_m0_pct": timely_m0,
            "timely_acc_m15_pct": timely_m15,
            "pct_exit_f0": 100.0 * float(np.mean(early_exit)),
            "actual_defer_rate_pct": 100.0 * float(np.mean(defer)),
            "cnn_passes_per_track": cnn_passes,
            "mean_ms": float(lat.mean()),
            "p50_ms": float(lat.median()),
            "p95_ms": float(lat.quantile(0.95)),
            "latency_scope": "processing_only_excl_interframe_wait",
        }
        if fold_val is not None:
            rec[group_col] = int(fold_val)
        return rec

    pooled_rows = []
    for (cond, pol), blk in work.groupby(["condition", "policy"], sort=True):
        pooled_rows.append(_agg_block(blk, pol, cond))

    by_fold_rows = []
    for (fold_val, cond, pol), blk in work.groupby([group_col, "condition", "policy"], sort=True):
        by_fold_rows.append(_agg_block(blk, pol, cond, fold_val=fold_val))

    return pd.DataFrame(pooled_rows), pd.DataFrame(by_fold_rows)


def build_proposal_table1_data_split(
    inventory_summary: dict,
    manifest_df: pd.DataFrame,
    rare_exceptions_df: pd.DataFrame,
    pilot_info: dict,
    dataset_display_name: str = "GTSRB",
) -> pd.DataFrame:
    """Build Table 1 summarizing dataset inventory, splits, ROI growth, lighting, and ROI/crop correlation."""
    is_gtsrb = str(inventory_summary.get("dataset", "gtsrb")).lower() == "gtsrb"
    rows = [
        {"Mục": "Bộ dữ liệu", "Giá trị": str(dataset_display_name), "Ghi chú": str(inventory_summary.get("dataset", "gtsrb"))},
        {"Mục": "Tổng số dòng CSV nguồn", "Giá trị": str(inventory_summary.get("train_csv_rows", 0)), "Ghi chú": "Đọc toàn bộ CSV"},
        {"Mục": "Số track duy nhất trước lọc", "Giá trị": str(inventory_summary.get("raw_unique_tracks", 0)), "Ghi chú": "Theo cặp (frame0, frame15)"},
        {"Mục": "Số track hợp lệ sau kiểm kê", "Giá trị": str(inventory_summary.get("valid_tracks", 0)), "Ghi chú": "Đủ cặp, ROI hợp lệ, không trùng ảnh"},
    ]
    for cat, cnt in sorted((inventory_summary.get("excluded_by_category") or {}).items()):
        rows.append({"Mục": f"Loại do {cat}", "Giá trị": str(cnt), "Ghi chú": "Kiểm kê trước chia fold"})

    if is_gtsrb or int(pilot_info.get("n_pilot", 0)) > 0:
        rows.append({
            "Mục": "Loại tập pilot lịch sử",
            "Giá trị": str(pilot_info.get("n_pilot", 0)),
            "Ghi chú": f"status={pilot_info.get('status')}",
        })
    rows.append({
        "Mục": "Tổng N pool ngoài mẫu mới",
        "Giá trị": str(len(manifest_df)),
        "Ghi chú": f"Số lớp={manifest_df['class_id'].nunique()}",
    })
    for f in sorted(manifest_df["outer_fold"].unique()):
        sub_f = manifest_df[manifest_df["outer_fold"] == f]
        k_f = int(round(0.10 * len(sub_f)))
        n_bb_tr = int((manifest_df[f"fold_{f}_role"] == "backbone_train").sum())
        n_bb_val = int((manifest_df[f"fold_{f}_role"] == "backbone_val").sum())
        n_fit = int((manifest_df[f"fold_{f}_role"] == "dev_fit").sum())
        n_cal = int((manifest_df[f"fold_{f}_role"] == "dev_cal").sum())
        rows.append({
            "Mục": f"Fold {f} (test / bb_tr / bb_val / fit / cal)",
            "Giá trị": f"{len(sub_f)} / {n_bb_tr} / {n_bb_val} / {n_fit} / {n_cal}",
            "Ghi chú": f"quota 10% test k={k_f}",
        })
    corr_pool = inventory_summary.get("roi_crop_corr_pool") or {}
    if corr_pool.get("pearson_r") is not None:
        rows.append({
            "Mục": "Tương quan log(ROI) vs log(khung ảnh) trên pool",
            "Giá trị": f"Pearson={corr_pool['pearson_r']:.4f}, Spearman={corr_pool['spearman_r']:.4f}",
            "Ghi chú": f"N={corr_pool.get('n', len(manifest_df))}",
        })
    elif not is_gtsrb:
        rows.append({
            "Mục": "Tương quan log(ROI) vs log(khung ảnh) trên pool",
            "Giá trị": "Không xác định (khung ảnh cố định, r = 0 / hằng số)",
            "Ghi chú": "Loại bỏ hoàn toàn crop bias trên ảnh toàn khung",
        })
    growth = inventory_summary.get("roi_growth_summary") or {}
    if growth:
        rows.append({
            "Mục": "Tăng trưởng diện tích ROI (F15 / F0)",
            "Giá trị": f"median={growth['median_f15_over_f0_area_ratio']:.2f}x, mean={growth['mean_f15_over_f0_area_ratio']:.2f}x",
            "Ghi chú": f"{growth['pct_growing_f15_gt_f0']:.1f}% track có ROI lớn dần",
        })
    lighting_counts = inventory_summary.get("lighting_counts") or {}
    if lighting_counts:
        l_str = ", ".join(f"{k}={v}" for k, v in sorted(lighting_counts.items()))
        rows.append({
            "Mục": "Phân bố ánh sáng thực tế",
            "Giá trị": l_str,
            "Ghi chú": "Chuỗi video ngày/đêm tự nhiên",
        })
    rows.append({
        "Mục": "Ngoại lệ lớp hiếm (vai trò = 0)",
        "Giá trị": str(len(rare_exceptions_df)),
        "Ghi chú": "Công khai trước đánh giá",
    })
    return pd.DataFrame(rows)


def build_proposal_table2_clean_accuracy(
    fixed_clean_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    oof_clean_df: pd.DataFrame,
    group_col: str = "fold",
) -> pd.DataFrame:
    """Build Table 2 on clean_clean@10% pooled by track count, auditing net gain against oof_clean_df."""
    from .fixed_budget import budget_k, proposal_router_scores, select_topk_mask
    from .routers import PROPOSAL_ALL_ROUTERS, PROPOSAL_DISPLAY_LABELS

    if fixed_clean_df.empty or oof_clean_df.empty:
        return pd.DataFrame()
    total_n = int(len(oof_clean_df))
    y_all = oof_clean_df["class_id"].to_numpy(dtype=np.int64)
    p0_all = oof_clean_df["p0"].to_numpy(dtype=np.int64)
    pf_all = oof_clean_df["pf"].to_numpy(dtype=np.int64)
    g_all = (pf_all == y_all).astype(np.int64) - (p0_all == y_all).astype(np.int64)
    f0_acc_pool = float((p0_all == y_all).mean())

    boot_lookup = {}
    if boot_df is not None and not boot_df.empty:
        for r in boot_df.itertuples(index=False):
            boot_lookup[(str(r.router_a), str(r.router_b))] = r

    order_keys = ["random_expected", *[k for k in PROPOSAL_ALL_ROUTERS if k in set(fixed_clean_df["router"])], "oracle"]
    rows = []
    for r_key in order_keys:
        sub = fixed_clean_df[fixed_clean_df["router"] == r_key]
        if sub.empty:
            continue
        defers = float(sub["defers"].sum())
        fixed = float(sub["fixed_errors"].sum())
        intro = float(sub["introduced_errors"].sum())
        net_gain = float(sub["net_correct_gain"].sum())
        pooled_acc = f0_acc_pool + net_gain / float(total_n)

        # Strict audit against per-track g in oof_clean_df for every deterministic router and oracle.
        if r_key != "random_expected":
            recomputed_net = 0
            for _, blk in oof_clean_df.groupby(group_col, sort=True):
                k_f = budget_k(len(blk), float(sub["budget"].iloc[0]))
                ids = blk["track_id"].to_numpy()
                tk = blk["tie_break_key"].astype(str).to_numpy() if "tie_break_key" in blk.columns else None
                y_b = blk["class_id"].to_numpy(dtype=np.int64)
                g_b = (blk["pf"].to_numpy(dtype=np.int64) == y_b).astype(np.int64) - (blk["p0"].to_numpy(dtype=np.int64) == y_b).astype(np.int64)
                sc = g_b.astype(np.float64) if r_key == "oracle" else proposal_router_scores(blk, (r_key,))[r_key]
                mask = select_topk_mask(sc, ids, k_f, tie_keys=tk)
                recomputed_net += int(g_b[mask].sum())
            if abs(recomputed_net - net_gain) > 1e-6:
                raise AssertionError(f"Table 2 audit mismatch for {r_key}: table={net_gain} vs log={recomputed_net}")

        b_margin = boot_lookup.get((r_key, "margin"))
        b_g0 = boot_lookup.get((r_key, "g0"))
        rows.append({
            "router": r_key,
            "Router": PROPOSAL_DISPLAY_LABELS.get(r_key, r_key),
            "N": total_n,
            "Quota lượt": int(round(defers)),
            "Accuracy (%)": round(100.0 * pooled_acc, 3),
            "Sửa sai": round(fixed, 2),
            "Làm sai": round(intro, 2),
            "Tăng ròng (g)": round(net_gain, 2),
            "Δ vs Margin (pp)": "" if b_margin is None else f"{b_margin.diff_pp:+.2f} [{b_margin.ci_low_pp:+.2f}, {b_margin.ci_high_pp:+.2f}]",
            "Δ vs g0 (pp)": "" if b_g0 is None else f"{b_g0.diff_pp:+.2f} [{b_g0.ci_low_pp:+.2f}, {b_g0.ci_high_pp:+.2f}]",
            "accuracy_raw": pooled_acc,
            "f0_accuracy_raw": f0_acc_pool,
            "total_g_sum": int(g_all.sum()),
        })
    return pd.DataFrame(rows)


def plot_proposal_figure1_dual_oracle(rq2_df: pd.DataFrame, rq2_boot_df: pd.DataFrame, out_path):
    """Plot Figure 1: Dual Oracle bounds (Oracle riêng vs Oracle chung vs routers) on F0-matched pairs."""
    if rq2_df.empty:
        raise ValueError("rq2_df is empty; cannot plot Figure 1")
    pairs = list(dict.fromkeys(rq2_df["pair"].tolist()))
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 4.4), layout="constrained", squeeze=False)
    routers_order = ["confidence", "margin", "g0", "g1_roi"]
    from .routers import PROPOSAL_DISPLAY_LABELS

    boot_map = {}
    if rq2_boot_df is not None and not rq2_boot_df.empty:
        for row in rq2_boot_df.itertuples(index=False):
            boot_map[(str(row.pair), str(row.router))] = row

    for idx, pair_label in enumerate(pairs):
        ax = axes[0][idx]
        sub = rq2_df[rq2_df["pair"] == pair_label].set_index("router")
        labels, vals, lo_errs, hi_errs, colors = [], [], [], [], []
        for r_key in routers_order:
            if r_key not in sub.index:
                continue
            v = float(sub.loc[r_key, "acc_router_pct"])
            b = boot_map.get((pair_label, r_key))
            labels.append(PROPOSAL_DISPLAY_LABELS.get(r_key, r_key))
            vals.append(v)
            lo_errs.append(max(0.0, v - float(b.acc_router_ci_low)) if b is not None else 0.0)
            hi_errs.append(max(0.0, float(b.acc_router_ci_high) - v) if b is not None else 0.0)
            colors.append("#2b6cb0" if r_key == "g1_roi" else "#718096")

        first_row = sub.iloc[0]
        v_shr = float(first_row["acc_oracle_shared_pct"])
        v_sep = float(first_row["acc_oracle_separate_pct"])
        b0 = boot_map.get((pair_label, next(iter(sub.index))))
        labels.extend(["Oracle chung", "Oracle riêng"])
        vals.extend([v_shr, v_sep])
        lo_errs.extend([
            max(0.0, v_shr - float(b0.acc_oracle_shared_ci_low)) if b0 is not None else 0.0,
            max(0.0, v_sep - float(b0.acc_oracle_separate_ci_low)) if b0 is not None else 0.0,
        ])
        hi_errs.extend([
            max(0.0, float(b0.acc_oracle_shared_ci_high) - v_shr) if b0 is not None else 0.0,
            max(0.0, float(b0.acc_oracle_separate_ci_high) - v_sep) if b0 is not None else 0.0,
        ])
        colors.extend(["#dd6b20", "#c53030"])

        x = np.arange(len(labels))
        ax.bar(x, vals, color=colors, alpha=0.88, yerr=[lo_errs, hi_errs], capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Accuracy trung bình 2 trạng thái (%)")
        ax.set_title(pair_label)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Hình 1. Hai cận Oracle ghép cặp và khoảng cách tới router khung 0", fontsize=11)
    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_proposal_figure2_timely_accuracy(rq3_summary_df: pd.DataFrame, out_path):
    """Plot Figure 2: Timely accuracy at Milestone 0 vs Milestone 15 and processing cost."""
    if rq3_summary_df.empty:
        raise ValueError("rq3_summary_df is empty; cannot plot Figure 2")
    clean_df = rq3_summary_df[rq3_summary_df["condition"] == "clean_clean"]
    if clean_df.empty:
        clean_df = rq3_summary_df

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    x = np.arange(len(clean_df))
    w = 0.36
    ax0.bar(x - w / 2, clean_df["timely_acc_m0_pct"], width=w, label="Mốc 0 (thoát sớm & đúng)", color="#3182ce")
    ax0.bar(x + w / 2, clean_df["timely_acc_m15_pct"], width=w, label="Mốc 15 (đúng cuối)", color="#2f855a")
    ax0.set_xticks(x)
    ax0.set_xticklabels(clean_df["label"], rotation=22, ha="right", fontsize=8.5)
    ax0.set_ylabel("Tỷ lệ đúng kịp (%)")
    ax0.set_title("Độ chính xác đúng kịp ở Mốc 0 và Mốc 15")
    ax0.legend(fontsize=8)
    ax0.grid(axis="y", alpha=0.25)

    for row in clean_df.itertuples(index=False):
        ax1.scatter(float(row.mean_ms), float(row.timely_acc_m15_pct), s=65, zorder=3)
        ax1.annotate(
            f"{row.label}\n({row.cnn_passes_per_track:.2f} CNN)",
            (float(row.mean_ms), float(row.timely_acc_m15_pct)),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )
    ax1.set_xlabel("Thời gian xử lý TB, batch 1 (ms/biển, không gồm chờ giữa khung)")
    ax1.set_ylabel("Accuracy cuối tại Mốc 15 (%)")
    ax1.set_title("Chi phí xử lý online vs Độ chính xác")
    ax1.grid(alpha=0.25)

    fig.suptitle("Hình 2. Tỷ lệ đúng kịp và chi phí xử lý online (ảnh sạch)", fontsize=11)
    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def paired_multiseed_oof_bootstrap(
    oof_all_df: pd.DataFrame,
    contrasts: list[tuple[str, str, str, str]],
    condition: str = "clean_clean",
    budget: float = 0.10,
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 17,
    group_col: str = "fold",
    practical_margin_pp: float = 1.0,
    chunk_size: int = 500,
) -> pd.DataFrame:
    """Shared-track stratified-by-fold bootstrap across multiple training seeds.

    Evaluates the exact same N unique tracks across all seeds (never pooling S*N as independent).
    """
    from .fixed_budget import budget_k, proposal_router_scores, rank_priorities, select_topk_mask

    sub = oof_all_df[oof_all_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        raise ValueError(f"No rows for condition={condition!r} in paired_multiseed_oof_bootstrap")
    if "seed" not in sub.columns:
        sub["seed"] = 0
    if group_col not in sub.columns:
        sub[group_col] = 0
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")

    seeds = sorted(int(s) for s in sub["seed"].unique())
    needed_routers = sorted({r for r_a, r_b, _, _ in contrasts for r in (r_a, r_b)})

    ref_fold_tracks = {}
    seed_fold_cache: dict[int, dict[int, dict]] = {}
    fold_ids = sorted(int(f) for f in sub[group_col].unique())
    total_n = 0

    for s_val in seeds:
        s_sub = sub[sub["seed"] == s_val]
        seed_fold_cache[s_val] = {}
        s_total_n = 0
        for f in fold_ids:
            blk = s_sub[s_sub[group_col] == f].sort_values("track_id").reset_index(drop=True)
            if blk["track_id"].duplicated().any():
                raise ValueError(f"Duplicate track_id in seed={s_val}, {group_col}={f}, condition={condition}")
            ids = blk["track_id"].astype(str).tolist()
            if f not in ref_fold_tracks:
                ref_fold_tracks[f] = ids
            elif ids != ref_fold_tracks[f]:
                raise AssertionError(f"Seed {s_val} fold {f} tracks differ from seed {seeds[0]}")

            n_f = len(blk)
            k_f = budget_k(n_f, float(budget))
            ids_arr = blk["track_id"].to_numpy()
            tie_keys = blk["tie_break_key"].astype(str).to_numpy() if "tie_break_key" in blk.columns else None
            y = blk["class_id"].to_numpy(dtype=np.int64)
            p0_ok = (blk["p0"].to_numpy(dtype=np.int64) == y).astype(np.float64)
            gain = (blk["pf"].to_numpy(dtype=np.int64) == y).astype(np.float64) - p0_ok
            scores = proposal_router_scores(blk, router_keys=needed_routers)

            masks, correct_vecs, prios = {}, {}, {}
            for r_key in needed_routers:
                m = select_topk_mask(scores[r_key], ids_arr, k_f, tie_keys=tie_keys)
                masks[r_key] = m
                correct_vecs[r_key] = np.where(m, p0_ok + gain, p0_ok)
                prios[r_key] = rank_priorities(scores[r_key], ids_arr, tie_keys=tie_keys)

            seed_fold_cache[s_val][f] = {
                "n": n_f,
                "k": k_f,
                "gain": gain,
                "masks": masks,
                "correct_vecs": correct_vecs,
                "prios": prios,
            }
            s_total_n += n_f
        total_n = s_total_n

    boot_fixed = {c: np.empty(int(n_bootstrap), dtype=np.float64) for c in contrasts}
    boot_rerank = {c: np.empty(int(n_bootstrap), dtype=np.float64) for c in contrasts}

    rng = np.random.default_rng(int(bootstrap_seed))
    done = 0
    step = max(1, int(chunk_size))
    n_seeds = len(seeds)
    while done < int(n_bootstrap):
        c_len = min(step, int(n_bootstrap) - done)
        sum_fixed = {c: np.zeros(c_len, dtype=np.float64) for c in contrasts}
        sum_rerank = {c: np.zeros(c_len, dtype=np.float64) for c in contrasts}

        for f in fold_ids:
            n_f = len(ref_fold_tracks[f])
            k_f = budget_k(n_f, float(budget))
            # Shared track indices across ALL seeds for this bootstrap draw.
            idx = rng.integers(0, n_f, size=(c_len, n_f))

            for s_val in seeds:
                fc = seed_fold_cache[s_val][f]
                gain_b = fc["gain"][idx]
                rerank_sel_gain = {}
                for r_key in needed_routers:
                    if k_f == 0:
                        rerank_sel_gain[r_key] = np.zeros(c_len, dtype=np.float64)
                    elif k_f == n_f:
                        rerank_sel_gain[r_key] = gain_b.sum(axis=1)
                    else:
                        prio_b = fc["prios"][r_key][idx]
                        top_pos = np.argpartition(prio_b, k_f - 1, axis=1)[:, :k_f]
                        rerank_sel_gain[r_key] = np.take_along_axis(gain_b, top_pos, axis=1).sum(axis=1)

                for c in contrasts:
                    r_a, r_b, _, _ = c
                    diff_f = fc["correct_vecs"][r_a][idx] - fc["correct_vecs"][r_b][idx]
                    sum_fixed[c] += diff_f.sum(axis=1) / float(n_seeds)
                    sum_rerank[c] += (rerank_sel_gain[r_a] - rerank_sel_gain[r_b]) / float(n_seeds)

        for c in contrasts:
            boot_fixed[c][done:done + c_len] = 100.0 * sum_fixed[c] / float(total_n)
            boot_rerank[c][done:done + c_len] = 100.0 * sum_rerank[c] / float(total_n)
        done += c_len

    rows = []
    for c in contrasts:
        r_a, r_b, label, family = c
        seed_diffs_pp = []
        seed_nets = []
        seed_only_a_sel = []
        seed_n_only_a_ok = []
        seed_n_only_b_ok = []
        for s_val in seeds:
            tot_a = sum(int(seed_fold_cache[s_val][f]["correct_vecs"][r_a].sum()) for f in fold_ids)
            tot_b = sum(int(seed_fold_cache[s_val][f]["correct_vecs"][r_b].sum()) for f in fold_ids)
            net_d = tot_a - tot_b
            seed_nets.append(net_d)
            seed_diffs_pp.append(100.0 * float(net_d) / float(total_n))
            only_a_cnt = 0
            a_ok_cnt = 0
            b_ok_cnt = 0
            for f in fold_ids:
                fc = seed_fold_cache[s_val][f]
                ma = fc["masks"][r_a]
                mb = fc["masks"][r_b]
                only_a_cnt += int(np.sum(ma & (~mb)))
                ca = fc["correct_vecs"][r_a] > 0.5
                cb = fc["correct_vecs"][r_b] > 0.5
                a_ok_cnt += int(np.sum(ca & (~cb)))
                b_ok_cnt += int(np.sum((~ca) & cb))
            seed_only_a_sel.append(only_a_cnt)
            seed_n_only_a_ok.append(a_ok_cnt)
            seed_n_only_b_ok.append(b_ok_cnt)

        b_fix = boot_fixed[c]
        b_rr = boot_rerank[c]
        lo, hi = np.quantile(b_fix, [0.025, 0.975])
        rr_lo, rr_hi = np.quantile(b_rr, [0.025, 0.975])
        p_val = _two_sided_boot_p(b_fix)
        rr_p_val = _two_sided_boot_p(b_rr)
        dis_corr = [a + b for a, b in zip(seed_n_only_a_ok, seed_n_only_b_ok)]

        row = {
            "condition": str(condition),
            "budget": float(budget),
            "comparison": f"{r_a}_vs_{r_b}",
            "label": str(label),
            "family": str(family),
            "router_a": str(r_a),
            "router_b": str(r_b),
            "n_unique_tracks": int(total_n),
            "n_folds": int(len(fold_ids)),
            "n_seeds": int(n_seeds),
            "seeds": ",".join(str(s) for s in seeds),
            "bootstrap_seed": int(bootstrap_seed),
            "mean_diff_pp": float(np.mean(seed_diffs_pp)),
            "sd_seed_diff_pp": float(np.std(seed_diffs_pp, ddof=1)) if n_seeds > 1 else 0.0,
            "min_diff_pp": float(np.min(seed_diffs_pp)),
            "max_diff_pp": float(np.max(seed_diffs_pp)),
            "mean_net_diff": float(np.mean(seed_nets)),
            "sd_seed_net_diff": float(np.std(seed_nets, ddof=1)) if n_seeds > 1 else 0.0,
            "min_net_diff": float(np.min(seed_nets)),
            "max_net_diff": float(np.max(seed_nets)),
            "ci_low_pp": float(lo),
            "ci_high_pp": float(hi),
            "p_value": float(p_val),
            "p_holm": np.nan,
            "rerank_ci_low_pp": float(rr_lo),
            "rerank_ci_high_pp": float(rr_hi),
            "rerank_p_value": float(rr_p_val),
            "mean_only_a_selected": float(np.mean(seed_only_a_sel)),
            "mean_n_only_a_correct": float(np.mean(seed_n_only_a_ok)),
            "mean_n_only_b_correct": float(np.mean(seed_n_only_b_ok)),
            "mean_n_disagree_correctness": float(np.mean(dis_corr)),
            "mean_p_disagree_correctness": float(np.mean(dis_corr) / float(total_n)),
            "h1_supported": bool(lo > 0.0),
            "meets_practical_1pp": bool(lo >= float(practical_margin_pp)),
            "n_bootstrap": int(n_bootstrap),
        }
        for s_val, nd, dp in zip(seeds, seed_nets, seed_diffs_pp):
            row[f"seed_{s_val}_net_diff"] = int(nd)
            row[f"seed_{s_val}_diff_pp"] = float(dp)
        rows.append(row)

    df = pd.DataFrame(rows)
    for fam, grp in df.groupby("family", sort=False):
        if fam == "primary" or len(grp) <= 1:
            continue
        adj = holm_bonferroni(grp["p_value"].to_numpy(dtype=float))
        df.loc[grp.index, "p_holm"] = adj
    return df


def _simulate_paired_power_at_n(
    n_tracks: int,
    p_dis: float,
    target_delta: float,
    rng: np.random.Generator,
    n_sim: int,
) -> float:
    """Monte Carlo empirical rejection rate for two-sided paired McNemar/Wald test at alpha=0.05."""
    p_eff = max(float(p_dis), float(target_delta) + 1e-9)
    p10 = 0.5 * (p_eff + float(target_delta))
    p01 = 0.5 * (p_eff - float(target_delta))
    p00_11 = max(0.0, 1.0 - p10 - p01)
    probs = np.array([p10, p01, p00_11], dtype=np.float64)
    probs /= probs.sum()
    draws = rng.multinomial(int(n_tracks), probs, size=int(n_sim))
    n10 = draws[:, 0].astype(np.float64)
    n01 = draws[:, 1].astype(np.float64)
    denom = np.sqrt(np.maximum(1.0, n10 + n01))
    z = np.abs(n10 - n01) / denom
    valid = (n10 + n01) > 0
    return float(np.mean(valid & (z >= 1.959963984540054)))


def compute_paired_disagreement_power(
    oof_all_df: pd.DataFrame,
    contrasts=None,
    condition: str = "clean_clean",
    budget: float = 0.10,
    target_pp: float = 1.0,
    alpha: float = 0.05,
    target_power: float = 0.80,
    n_sim: int = 2000,
    sim_seed: int = 17,
    group_col: str = "fold",
) -> pd.DataFrame:
    """Estimate paired-disagreement power & sample size from correctness disagreement (never selection overlap)."""
    from .fixed_budget import compare_router_pair_fixed_budget

    sub = oof_all_df[oof_all_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        return pd.DataFrame()
    if "seed" not in sub.columns:
        sub["seed"] = 0
    if group_col not in sub.columns:
        sub[group_col] = 0

    if contrasts is None:
        contrasts = [
            ("g1_roi", "margin", "Ridge + ROI − Margin (Chính H1)", "primary"),
            ("g1_roi", "g0", "Ridge + ROI − Ridge xác suất (Giá trị ROI)", "secondary_clean"),
        ]

    seeds = sorted(int(s) for s in sub["seed"].unique())
    target_delta = float(target_pp) / 100.0
    # z_{1-alpha/2} + z_{0.80} for standard two-sided alpha=0.05, power=0.80 (computed from normal approx if default).
    z_alpha = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else 1.959963984540054
    z_beta = 0.8416212335729143 if abs(target_power - 0.80) < 1e-9 else 0.8416212335729143

    rng = np.random.default_rng(int(sim_seed))
    rows = []

    for r_a, r_b, label, family in contrasts:
        per_seed = []
        for s_val in seeds:
            s_df = sub[sub["seed"] == s_val]
            cmp_res = compare_router_pair_fixed_budget(
                s_df, r_a, r_b, budget=float(budget), condition=condition, group_col=group_col
            )
            per_seed.append(cmp_res)

        n_tracks = int(per_seed[0]["n_tracks"])
        mean_sel_dis = float(np.mean([c["only_a_selected"] for c in per_seed]))
        mean_a_ok = float(np.mean([c["n_only_a_correct"] for c in per_seed]))
        mean_b_ok = float(np.mean([c["n_only_b_correct"] for c in per_seed]))
        mean_corr_dis = float(np.mean([c["n_disagree_correctness"] for c in per_seed]))
        p_dis = float(mean_corr_dis / float(max(1, n_tracks)))

        p_eff = max(p_dis, target_delta + 1e-6)
        se_null = np.sqrt(p_eff)
        se_alt = np.sqrt(max(1e-9, p_eff - target_delta * target_delta))
        n_analytical = int(np.ceil(((z_alpha * se_null + z_beta * se_alt) / max(1e-9, target_delta)) ** 2))

        achieved_power = _simulate_paired_power_at_n(n_tracks, p_eff, target_delta, rng, int(n_sim))
        # Binary search for simulated N achieving target_power for +target_pp.
        lo_n = max(50, int(0.5 * n_analytical))
        hi_n = max(lo_n + 100, int(2.0 * n_analytical))
        while _simulate_paired_power_at_n(hi_n, p_eff, target_delta, rng, max(300, int(n_sim) // 2)) < float(target_power):
            hi_n *= 2
            if hi_n > 200000:
                break
        while hi_n - lo_n > 25:
            mid = (lo_n + hi_n) // 2
            pw = _simulate_paired_power_at_n(mid, p_eff, target_delta, rng, max(400, int(n_sim) // 2))
            if pw >= float(target_power):
                hi_n = mid
            else:
                lo_n = mid
        sim_n_80 = int(hi_n)

        rows.append({
            "comparison": f"{r_a}_vs_{r_b}",
            "label": str(label),
            "family": str(family),
            "condition": str(condition),
            "budget": float(budget),
            "n_tracks": n_tracks,
            "n_seeds": int(len(seeds)),
            "mean_only_a_selected": mean_sel_dis,
            "mean_n_only_a_correct": mean_a_ok,
            "mean_n_only_b_correct": mean_b_ok,
            "mean_n_disagree_correctness": mean_corr_dis,
            "p_disagree_correctness": p_dis,
            "target_delta_pp": float(target_pp),
            "alpha": float(alpha),
            "target_power": float(target_power),
            "achieved_power_at_current_n": float(achieved_power),
            "analytical_n_for_target_power": n_analytical,
            "sim_n_for_target_power": sim_n_80,
            "n_sim_draws": int(n_sim),
            "assumptions": (
                f"Paired multinomial correctness disagreement p_dis={p_dis:.4f} (not selection overlap); "
                f"i.i.d. tracks, fixed backbone/router, two-sided alpha={alpha}, target=+{target_pp:.1f} pp."
            ),
        })
    return pd.DataFrame(rows)


def build_rq3_horizon_tradeoff_table(
    rq3_summary_df: pd.DataFrame,
    condition: str = "clean_clean",
    online_timing_scope: str = "primary_seed_17_processing_time_only",
) -> pd.DataFrame:
    """Build reviewer-ready F0 vs F15 decision-horizon table from RQ3 online summary."""
    if rq3_summary_df.empty:
        return pd.DataFrame()
    sub = rq3_summary_df[rq3_summary_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        return pd.DataFrame()

    order = ["frame0", "g1_roi", "margin", "g0", "confidence", "frame15", "always_both"]
    name_map = {
        "frame0": "F0-only",
        "g1_roi": "Ridge + ROI (g1_roi)",
        "margin": "Margin",
        "g0": "Ridge xác suất (g0)",
        "confidence": "Confidence",
        "frame15": "F15-only",
        "always_both": "Always Both",
    }
    sub["_ord"] = sub["router"].map(lambda r: order.index(str(r)) if str(r) in order else 99)
    sub = sub.sort_values(["_ord", "router"]).reset_index(drop=True)

    rows = []
    for r in sub.itertuples(index=False):
        r_key = str(r.router)
        rows.append({
            "condition": str(condition),
            "policy": str(r.policy),
            "router": r_key,
            "Chính sách": name_map.get(r_key, str(r.label)),
            "N": int(r.n_tracks),
            "Trả lời được tại F0 (%)": round(float(r.pct_exit_f0), 2),
            "Đúng tại F0 / toàn bộ biển (%)": round(float(r.timely_acc_m0_pct), 2),
            "Đúng tính đến F15 (%)": round(float(r.timely_acc_m15_pct), 2),
            "Lượt CNN/biển": round(float(r.cnn_passes_per_track), 3),
            "Thời gian xử lý TB (ms)": round(float(r.mean_ms), 3),
            "P95 xử lý (ms)": round(float(r.p95_ms), 3),
            "Phạm vi đo": online_timing_scope,
        })
    return pd.DataFrame(rows)


def build_early_exit_tradeoff_curve(
    cal_all_df: pd.DataFrame,
    oof_all_df: pd.DataFrame,
    cfg: dict,
    budgets=None,
    routers=("g1_roi", "margin", "g0", "confidence"),
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> pd.DataFrame:
    """Sweep dev_cal-calibrated deferral thresholds to trace F0-answered vs final-accuracy tradeoff."""
    from .policies import Rule, build_proposal_online_rules, offline_outcomes
    from .routers import PROPOSAL_DISPLAY_LABELS, ProposalRouterBundle

    if cal_all_df.empty or oof_all_df.empty:
        return pd.DataFrame()
    p_cfg = cfg.get("proposal", cfg)
    budget_grid = [
        float(b)
        for b in (budgets if budgets is not None else p_cfg.get("early_exit_curve_budgets", [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0]))
    ]
    cal_work = cal_all_df[cal_all_df["condition"].astype(str) == "clean_clean"].copy()
    oof_work = oof_all_df[oof_all_df["condition"].astype(str) == str(condition)].copy()
    if cal_work.empty or oof_work.empty:
        return pd.DataFrame()
    if "seed" not in cal_work.columns:
        cal_work["seed"] = int(p_cfg.get("primary_seed", 17))
    if "seed" not in oof_work.columns:
        oof_work["seed"] = int(p_cfg.get("primary_seed", 17))

    seeds = sorted(int(s) for s in set(cal_work["seed"].unique()) & set(oof_work["seed"].unique()))
    per_seed_rows = []
    dummy_bundle = ProposalRouterBundle(predictors={}, selected_alphas={}, fold=0, seed=0)

    for s_val in seeds:
        c_s = cal_work[cal_work["seed"] == s_val]
        o_s = oof_work[oof_work["seed"] == s_val]
        folds = sorted(int(f) for f in o_s[group_col].unique())

        for b_val in budget_grid:
            cfg_b = {**cfg, "defer_budget": float(b_val), "proposal": {**p_cfg, "defer_budget": float(b_val)}}
            accum: dict[str, dict] = {}
            for f_id in folds:
                cal_f = c_s[c_s[group_col] == f_id].reset_index(drop=True)
                oof_f = o_s[o_s[group_col] == f_id].reset_index(drop=True)
                if cal_f.empty or oof_f.empty:
                    continue
                rules = build_proposal_online_rules(cal_f, cfg_b, router_keys=routers)
                y_f = oof_f["class_id"].to_numpy(dtype=np.int64)
                for rule in rules:
                    r_key = rule.base_router()
                    if b_val not in (0.0, 0.10, 1.0) and r_key in ("frame0", "frame15", "always_both"):
                        continue
                    if b_val >= 1.0 - 1e-12 and r_key not in ("frame0", "frame15", "always_both"):
                        defer_arr = np.ones(len(oof_f), dtype=bool)
                        pred_arr = oof_f["pf"].to_numpy(dtype=np.int64)
                    else:
                        _, defer_arr, pred_arr = offline_outcomes(rule, oof_f, dummy_bundle, seed=s_val)
                    correct = (pred_arr == y_f)
                    if r_key in ("frame15", "always_both"):
                        early_exit = np.zeros(len(oof_f), dtype=bool)
                    elif r_key == "frame0":
                        early_exit = np.ones(len(oof_f), dtype=bool)
                    else:
                        early_exit = ~defer_arr
                    cnn_passes = (
                        np.ones(len(oof_f), dtype=np.float64)
                        if r_key in ("frame0", "frame15")
                        else (2.0 * np.ones(len(oof_f), dtype=np.float64) if r_key == "always_both" else 1.0 + defer_arr.astype(np.float64))
                    )
                    slot = accum.setdefault(r_key, {"n": 0, "exit_f0": 0, "m0_ok": 0, "m15_ok": 0, "cnn": 0.0, "defer": 0})
                    slot["n"] += int(len(oof_f))
                    slot["exit_f0"] += int(early_exit.sum())
                    slot["m0_ok"] += int(np.sum(early_exit & correct))
                    slot["m15_ok"] += int(correct.sum())
                    slot["cnn"] += float(cnn_passes.sum())
                    slot["defer"] += int(defer_arr.sum())

            for r_key, slot in accum.items():
                n_tot = max(1, slot["n"])
                per_seed_rows.append({
                    "seed": int(s_val),
                    "condition": str(condition),
                    "cal_budget": float(b_val),
                    "router": str(r_key),
                    "label": PROPOSAL_DISPLAY_LABELS.get(r_key, r_key),
                    "n_tracks": int(slot["n"]),
                    "pct_exit_f0": 100.0 * float(slot["exit_f0"]) / float(n_tot),
                    "timely_acc_m0_pct": 100.0 * float(slot["m0_ok"]) / float(n_tot),
                    "timely_acc_m15_pct": 100.0 * float(slot["m15_ok"]) / float(n_tot),
                    "actual_defer_rate_pct": 100.0 * float(slot["defer"]) / float(n_tot),
                    "cnn_passes_per_track": float(slot["cnn"]) / float(n_tot),
                })

    per_seed_df = pd.DataFrame(per_seed_rows)
    if per_seed_df.empty:
        return per_seed_df

    out_rows = []
    for (r_key, cal_b), grp in per_seed_df.groupby(["router", "cal_budget"], sort=True):
        out_rows.append({
            "condition": str(condition),
            "cal_budget": float(cal_b),
            "router": str(r_key),
            "label": str(grp["label"].iloc[0]),
            "n_tracks": int(grp["n_tracks"].iloc[0]),
            "n_seeds": int(len(grp)),
            "pct_exit_f0": float(grp["pct_exit_f0"].mean()),
            "timely_acc_m0_pct": float(grp["timely_acc_m0_pct"].mean()),
            "timely_acc_m15_pct": float(grp["timely_acc_m15_pct"].mean()),
            "sd_timely_acc_m15_pct": float(grp["timely_acc_m15_pct"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "actual_defer_rate_pct": float(grp["actual_defer_rate_pct"].mean()),
            "cnn_passes_per_track": float(grp["cnn_passes_per_track"].mean()),
        })
    return pd.DataFrame(out_rows).sort_values(["router", "cal_budget"]).reset_index(drop=True)


def plot_proposal_figure_seed_stability(
    multiseed_by_seed_df: pd.DataFrame,
    multiseed_boot_df: pd.DataFrame,
    out_path,
    dataset_label: str = "GTSRB",
):
    """Plot per-seed stability of ROI − Margin and ROI − g0 (pp) with 0 and +1 pp references."""
    if multiseed_by_seed_df.empty:
        raise ValueError("multiseed_by_seed_df is empty; cannot plot seed stability figure")
    pooled = multiseed_by_seed_df[multiseed_by_seed_df["fold"] == "pooled"].sort_values("seed").reset_index(drop=True)
    if pooled.empty:
        raise ValueError("No pooled rows in multiseed_by_seed_df")

    n_tracks = int(pooled["n_tracks"].iloc[0]) if "n_tracks" in pooled.columns else 0
    seeds = pooled["seed"].astype(int).tolist()
    x = np.arange(len(seeds))
    boot_map = {}
    if multiseed_boot_df is not None and not multiseed_boot_df.empty:
        for r in multiseed_boot_df.itertuples(index=False):
            boot_map[str(r.comparison)] = r

    panels = [
        ("g1_roi_vs_g0", "roi_minus_g0_pp", "Ridge + ROI (g1_roi) − Ridge xác suất (g0)"),
        ("g1_roi_vs_margin", "roi_minus_margin_pp", "Ridge + ROI (g1_roi) − Margin (Chính H1)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained", sharey=True)
    for ax, (cmp_key, col, title) in zip(axes, panels):
        vals = pooled[col].to_numpy(dtype=np.float64)
        mean_v = float(np.mean(vals))
        colors = ["#2b6cb0" if v >= 0 else "#c53030" for v in vals]
        ax.bar(x, vals, width=0.55, color=colors, alpha=0.85, zorder=3)
        ax.axhline(0.0, color="#1a202c", linestyle="--", linewidth=1.1, label="Mốc 0 pp")
        ax.axhline(1.0, color="#d69e2e", linestyle=":", linewidth=1.4, label="Mốc thực dụng +1,0 pp")
        ax.axhline(mean_v, color="#2b6cb0", linestyle="-", linewidth=1.2, alpha=0.85, label=f"TB qua seed ({mean_v:+.2f} pp)")

        b_row = boot_map.get(cmp_key)
        if b_row is not None:
            ax.errorbar(
                [len(seeds) - 0.15],
                [float(b_row.mean_diff_pp)],
                yerr=[[max(0.0, float(b_row.mean_diff_pp) - float(b_row.ci_low_pp))], [max(0.0, float(b_row.ci_high_pp) - float(b_row.mean_diff_pp))]],
                fmt="D",
                color="#1a202c",
                capsize=4,
                zorder=4,
                label="TB ± CI 95% theo track",
            )

        for xi, v in zip(x, vals):
            ax.annotate(f"{v:+.2f}", (xi, v), textcoords="offset points", xytext=(0, 5 if v >= 0 else -11), ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Chênh lệch accuracy (điểm %)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(f"[{dataset_label}] Ổn định qua seed huấn luyện trên cùng {n_tracks:,} track (ảnh sạch, quota 10%)", fontsize=11)
    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def paired_lighting_bootstrap(
    oof_all_df: pd.DataFrame,
    contrasts: list[tuple[str, str, str, str]],
    condition: str = "clean_clean",
    budget: float = 0.10,
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 17,
    group_col: str = "fold",
    practical_margin_pp: float = 1.0,
) -> pd.DataFrame:
    """Run paired multi-seed track bootstrap separately for each natural lighting condition (day/night)."""
    if oof_all_df.empty or "lighting_condition" not in oof_all_df.columns:
        return pd.DataFrame()
    parts = []
    for light_val, l_df in oof_all_df.groupby("lighting_condition", sort=True):
        sub_c = l_df[l_df["condition"].astype(str) == str(condition)]
        if sub_c.empty:
            continue
        boot_l = paired_multiseed_oof_bootstrap(
            l_df,
            contrasts=contrasts,
            condition=condition,
            budget=budget,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            group_col=group_col,
            practical_margin_pp=practical_margin_pp,
        )
        boot_l.insert(0, "lighting_condition", str(light_val))
        parts.append(boot_l)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarize_rq3_by_lighting(
    online_df: pd.DataFrame,
    condition: str = "clean_clean",
    group_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize RQ3 online replay separately for day vs night on clean unblurred frames."""
    if online_df.empty or "lighting_condition" not in online_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    sub = online_df[online_df["condition"].astype(str) == str(condition)].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    parts = []
    horizon_parts = []
    for light_val, l_df in sub.groupby("lighting_condition", sort=True):
        sum_l, _ = summarize_rq3_online(l_df, group_col=group_col)
        if sum_l.empty:
            continue
        sum_l.insert(0, "lighting_condition", str(light_val))
        parts.append(sum_l)
        hor_l = build_rq3_horizon_tradeoff_table(
            sum_l, condition=condition, online_timing_scope=f"lighting={light_val}_processing_only"
        )
        if not hor_l.empty:
            hor_l.insert(0, "lighting_condition", str(light_val))
            horizon_parts.append(hor_l)

    sum_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    hor_df = pd.concat(horizon_parts, ignore_index=True) if horizon_parts else pd.DataFrame()
    return sum_df, hor_df


def plot_lighting_day_vs_night(
    rq1_lighting_df: pd.DataFrame,
    rq3_lighting_df: pd.DataFrame,
    out_path,
):
    """Plot Day vs Night comparison across RQ1 Fixed-Budget 10% and RQ3 Online Timely Accuracy."""
    if rq1_lighting_df.empty and rq3_lighting_df.empty:
        raise ValueError("Both rq1_lighting_df and rq3_lighting_df are empty")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), layout="constrained")
    ax0, ax1 = axes

    if not rq1_lighting_df.empty:
        routers_order = ["confidence", "margin", "g0", "g1_roi", "oracle"]
        present_r = [r for r in routers_order if r in set(rq1_lighting_df["router"].astype(str))]
        x = np.arange(len(present_r))
        w = 0.36
        for idx_l, (light_val, color, offset) in enumerate([("day", "#2b6cb0", -w / 2), ("night", "#1a202c", w / 2)]):
            sub = rq1_lighting_df[rq1_lighting_df["lighting_condition"] == light_val].set_index("router")
            if sub.empty:
                continue
            vals = [float(sub.loc[r, "mean_acc_pct"]) if r in sub.index else np.nan for r in present_r]
            errs = [float(sub.loc[r, "sd_acc_pct"]) if r in sub.index else 0.0 for r in present_r]
            ax0.bar(x + offset, vals, width=w, yerr=errs, capsize=3, color=color, alpha=0.88, label=f"{light_val}")
        ax0.set_xticks(x)
        ax0.set_xticklabels(present_r, rotation=20, ha="right", fontsize=8.5)
        ax0.set_ylabel("Accuracy ở quota 10% (%)")
        ax0.set_title("RQ1: Ngày vs Đêm thực tế (quota 10%)")
        ax0.legend(fontsize=8)
        ax0.grid(axis="y", alpha=0.25)

    if not rq3_lighting_df.empty:
        routers_order = ["frame0", "confidence", "margin", "g0", "g1_roi", "always_both"]
        present_r = [r for r in routers_order if r in set(rq3_lighting_df["router"].astype(str))]
        x = np.arange(len(present_r))
        w = 0.36
        for light_val, color, offset in [("day", "#2f855a", -w / 2), ("night", "#c53030", w / 2)]:
            sub = rq3_lighting_df[rq3_lighting_df["lighting_condition"] == light_val].set_index("router")
            if sub.empty:
                continue
            vals = [float(sub.loc[r, "timely_acc_m15_pct"]) if r in sub.index else np.nan for r in present_r]
            ax1.bar(x + offset, vals, width=w, color=color, alpha=0.88, label=f"{light_val} (F15 acc)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(present_r, rotation=20, ha="right", fontsize=8.5)
        ax1.set_ylabel("Đúng tính đến F15 (%)")
        ax1.set_title("RQ3 Online: Ngày vs Đêm (ngưỡng khóa trên dev_cal)")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

    fig.suptitle("Ảnh hưởng suy giảm ánh sáng tự nhiên (Ban ngày vs Ban đêm)", fontsize=11)
    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_early_exit_tradeoff_curve(curve_df: pd.DataFrame, out_path):
    """Plot F0-answered rate vs final F15 accuracy across calibrated deferral budgets."""
    if curve_df.empty:
        raise ValueError("curve_df is empty; cannot plot early-exit tradeoff curve")
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")

    for r_key, style, color in [
        ("g1_roi", "-o", "#2b6cb0"),
        ("margin", "-s", "#2f855a"),
        ("g0", "--^", "#805ad5"),
        ("confidence", ":d", "#718096"),
    ]:
        sub = curve_df[curve_df["router"] == r_key].sort_values("pct_exit_f0")
        if sub.empty:
            continue
        ax.plot(sub["pct_exit_f0"], sub["timely_acc_m15_pct"], style, color=color, linewidth=1.6, markersize=4.5, label=sub["label"].iloc[0])
        pt10 = sub[np.isclose(sub["cal_budget"], 0.10, atol=1e-9)]
        if not pt10.empty:
            ax.scatter(pt10["pct_exit_f0"], pt10["timely_acc_m15_pct"], s=85, edgecolors="#1a202c", facecolors=color, zorder=5)

    for ref_key, marker, color in [
        ("frame0", "*", "#dd6b20"),
        ("frame15", "P", "#c53030"),
        ("always_both", "X", "#1a202c"),
    ]:
        ref = curve_df[curve_df["router"] == ref_key]
        if not ref.empty:
            r0 = ref.iloc[0]
            ax.scatter([float(r0["pct_exit_f0"])], [float(r0["timely_acc_m15_pct"])], marker=marker, s=110, color=color, zorder=6, label=f"{r0['label']} ({r0['cnn_passes_per_track']:.1f} CNN)")

    ax.set_xlabel("Tỷ lệ biển trả lời được ngay tại F0 (%)")
    ax.set_ylabel("Độ chính xác cuối tính đến F15 (%)")
    ax.set_title("Đánh đổi giữa trả lời sớm tại F0 và độ chính xác cuối (ảnh sạch)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    out_path = os.fspath(out_path)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def write_proposal_summary(
    out_dir: Path,
    table1_df: pd.DataFrame,
    table2_df: pd.DataFrame,
    rq2_df: pd.DataFrame,
    rq3_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    meta: dict,
    multiseed_contrasts_df: pd.DataFrame | None = None,
    multiseed_boot_df: pd.DataFrame | None = None,
    overlap_display_df: pd.DataFrame | None = None,
    roi_strat_df: pd.DataFrame | None = None,
    interaction_df: pd.DataFrame | None = None,
    horizon_df: pd.DataFrame | None = None,
    power_df: pd.DataFrame | None = None,
    lighting_rq1_df: pd.DataFrame | None = None,
    lighting_boot_df: pd.DataFrame | None = None,
    day_to_night_df: pd.DataFrame | None = None,
    lighting_oracle_comp_df: pd.DataFrame | None = None,
    lighting_rq3_horizon_df: pd.DataFrame | None = None,
    has_lighting_figure: bool = False,
) -> Path:
    """Write comprehensive Vietnamese proposal_summary.md covering all revision and LISA analyses."""
    out_dir = Path(out_dir)
    repo_url = str(meta.get("repo_url", "https://github.com/ToanThinh1208/taimma-voi-defer")).rstrip("/")
    git_sha = str(meta.get("current_git_sha", "") or "")
    commit_url = f"{repo_url}/tree/{git_sha}" if git_sha and git_sha != "unknown" else repo_url
    train_seeds_str = ",".join(str(s) for s in meta.get("train_seeds", [meta.get("primary_seed", 17)]))
    dataset_key = str(meta.get("dataset", "gtsrb"))
    dataset_label = str(meta.get("dataset_display_name", "GTSRB"))
    config_rel = f"configs/{dataset_key}.yaml"
    n_pool_val = int(table2_df["N"].iloc[0]) if not table2_df.empty else 0

    lines = [
        f"# Báo cáo kết quả thực nghiệm TAIMMA {dataset_label} (Proposal ngoài mẫu 3 fold)",
        "",
        f"- Bộ dữ liệu: `{dataset_label}` (`{dataset_key}`) | Số lớp: `{meta.get('num_classes', 43)}` | Kho mã nguồn: {repo_url} · Commit chạy: {commit_url}",
        f"- Chế độ: `{meta.get('run_mode')}` | Mốc đề xuất gốc: `{meta.get('historical_commit_sha', '')}` | Nguồn manifest: `{meta.get('manifest_source', 'generated_from_split_seed')}`",
        f"- Seed chia dữ liệu (`split_seed`): `{meta.get('split_seed', 17)}` | Seed huấn luyện (`train_seeds`): `[{train_seeds_str}]` | Seed phá hòa: `{meta.get('tie_break_seed', 202604)}` | Seed bootstrap: `{meta.get('bootstrap_seed', 17)}`",
        f"- Fusion: `{meta.get('primary_fusion', 'mean')}` | Quota chính: `10%` | Bootstrap: `{meta.get('bootstrap_samples', 0):,}` | Cấu hình: `{config_rel}` | Manifest: `manifest.csv` | Khóa giao thức: `protocol_lock.json`",
        "",
        "## Bảng 1. Kiểm kê dữ liệu, kiểm tra chống rò rỉ và chia 3 fold ngoài",
        "",
        "| Mục | Giá trị | Ghi chú |",
        "|---|---|---|",
    ]
    for r in table1_df.itertuples(index=False):
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} |")

    lines.extend([
        "",
        "## Bảng 2. Độ chính xác trên ảnh sạch ở cùng quota 10% (seed chuẩn 17, gộp theo số track qua 3 fold)",
        "",
        "| Router | N | Lượt | Accuracy (%) | Sửa sai | Làm sai | Tăng ròng (g) | Δ vs Margin (pp) | Δ vs g0 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in table2_df.itertuples(index=False):
        lines.append(
            f"| {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8] or '-'} | {r[9] or '-'} |"
        )

    if multiseed_boot_df is not None and not multiseed_boot_df.empty:
        lines.extend([
            "",
            f"## Tổng hợp đa seed trên cùng {n_pool_val:,} track (tách biệt ROI − Margin và ROI − g0)",
            "",
            "| Phép so | Nhóm | TB (pp) | SD qua seed | Min–Max (pp) | CI 95% theo track (pp) | p_value | p_holm |",
            "|---|---|---:|---:|---|---|---:|---:|",
        ])
        for r in multiseed_boot_df.itertuples(index=False):
            ph = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
            lines.append(
                f"| {r.label} | {r.family} | {r.mean_diff_pp:+.3f} | {r.sd_seed_diff_pp:.3f} | "
                f"[{r.min_diff_pp:+.3f}, {r.max_diff_pp:+.3f}] | [{r.ci_low_pp:+.3f}, {r.ci_high_pp:+.3f}] | {r.p_value:.4f} | {ph} |"
            )
    elif multiseed_contrasts_df is not None and not multiseed_contrasts_df.empty:
        lines.extend([
            "",
            f"## Tổng hợp đa seed trên cùng {n_pool_val:,} track",
            "",
            "| Phép so | Nhóm | TB (pp) | SD | Min–Max (pp) |",
            "|---|---|---:|---:|---|",
        ])
        for r in multiseed_contrasts_df.itertuples(index=False):
            lines.append(
                f"| {r.label} | {r.family} | {r.mean_diff_pp:+.3f} | {r.sd_diff_pp:.3f} | [{r.min_diff_pp:+.3f}, {r.max_diff_pp:+.3f}] |"
            )

    if overlap_display_df is not None and not overlap_display_df.empty:
        lines.extend([
            "",
            "## Bảng 5. Đối chiếu lượt chọn giữa Ridge + ROI và Confidence (quota 10%, ảnh sạch)",
            "",
            "| Fold | N | Tổng quota (k) | Cả hai chọn | Chỉ một bên chọn (mỗi bên) | Riêng ROI ròng | Riêng Conf ròng | Chênh ròng |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in overlap_display_df.itertuples(index=False):
            lines.append(
                f"| {r[0]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[9]:+d} | {r[12]:+d} | {r[13]:+d} |"
            )

    if roi_strat_df is not None and not roi_strat_df.empty:
        lines.extend([
            "",
            "## Phân tích thăm dò: Phân tầng theo kích thước ROI (ngưỡng 1/3 và 2/3 học trên dev_fit)",
            "",
            "| Router | Nhóm ROI | N | Lượt TB | Δ lượt vs g0 | Sửa sai TB | Làm sai TB | Ròng TB | Δ ròng vs g0 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in roi_strat_df[roi_strat_df["router"].isin(["g0", "g1_roi", "margin", "g1_roi_interact"])].itertuples(index=False):
            lines.append(
                f"| {r.router_label} | {r.stratum_label} | {r.n_tracks} | {r.mean_selected:.1f} | "
                f"{r.mean_delta_selected_vs_g0:+.1f} | {r.mean_fixed_errors:.1f} | {r.mean_introduced_errors:.1f} | "
                f"{r.mean_net_gain:+.1f} | {r.mean_net_diff_vs_g0:+.1f} |"
            )

    if interaction_df is not None and not interaction_df.empty:
        lines.extend([
            "",
            "## Phân tích thăm dò: Tương tác ROI×Margin vs đối chứng Crop×Margin (cùng split & alpha grid)",
            "",
            "| Phép so | TB (pp) | SD | Min–Max (pp) |",
            "|---|---:|---:|---|",
        ])
        for r in interaction_df.itertuples(index=False):
            lines.append(
                f"| {r.label} | {r.mean_diff_pp:+.3f} | {r.sd_diff_pp:.3f} | [{r.min_diff_pp:+.3f}, {r.max_diff_pp:+.3f}] |"
            )

    if boot_df is not None and not boot_df.empty:
        lines.extend([
            "",
            "## Kiểm định giả thuyết H1 và các tương phản phụ trên seed chuẩn 17 (Bootstrap ghép cặp theo biển)",
            "",
            "| Phép so | Nhóm | Chênh (pp) | CI 95% cố định (pp) | CI 95% xếp lại top-k | p_value | p_holm | H1 (>0) | Mốc +1pp |",
            "|---|---|---:|---|---|---:|---:|:---:|:---:|",
        ])
        for r in boot_df.itertuples(index=False):
            ph = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "-"
            lines.append(
                f"| {r.label} | {r.family} | {r.diff_pp:+.3f} | [{r.ci_low_pp:+.3f}, {r.ci_high_pp:+.3f}] | "
                f"[{r.rerank_ci_low_pp:+.3f}, {r.rerank_ci_high_pp:+.3f}] | {r.p_value:.4f} | {ph} | "
                f"{'Có' if r.h1_supported else 'Không'} | {'Có' if r.meets_practical_1pp else 'Không'} |"
            )

    if rq2_df is not None and not rq2_df.empty:
        lines.extend([
            "",
            "## RQ2. Hai cận Oracle trên cặp điều kiện cùng Frame-0 (F0 trả lời khi bỏ qua, fusion khi chọn)",
            "",
            "| Cặp điều kiện | Router | Router (%) | Oracle chung (%) | Oracle riêng (%) | Khoảng cách→chung (pp) | Chung→riêng (pp) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in rq2_df.itertuples(index=False):
            lines.append(
                f"| {r.pair} | {r.router} | {r.acc_router_pct:.2f} | {r.acc_oracle_shared_pct:.2f} | "
                f"{r.acc_oracle_separate_pct:.2f} | {r.gap_router_to_shared_pp:+.2f} | {r.gap_shared_to_separate_pp:+.2f} |"
            )

    if horizon_df is not None and not horizon_df.empty:
        lines.extend([
            "",
            "## RQ3. So sánh chính sách theo thời hạn trả lời F0 vs F15 (ảnh sạch; thời gian T4 chỉ là xử lý ảnh)",
            "",
            "| Chính sách | Trả lời được tại F0 (%) | Đúng tại F0 / toàn bộ biển (%) | Đúng tính đến F15 (%) | Lượt CNN/biển | TB xử lý (ms) | P95 xử lý (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in horizon_df.itertuples(index=False):
            lines.append(
                f"| {r[3]} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8]:.3f} | {r[9]:.3f} | {r[10]:.3f} |"
            )
        lines.append("")
        lines.append("*Lưu ý phạm vi*: Chỉ gọi các mốc là `F0` và `F15`; giá trị ms là thời gian xử lý trên GPU ở batch 1 (không đo khoảng chờ vật lý giữa khung `D`). Nếu mọi biển đều được phép chờ `F15`, `F15-only` là lựa chọn 1 lượt CNN đạt độ chính xác cao nhất; router tạo đánh đổi ở giữa khi cần trả lời sớm một phần biển tại `F0`.")

    if power_df is not None and not power_df.empty:
        lines.extend([
            "",
            "## Phân tích độ nhạy cỡ mẫu theo bất đồng đúng/sai ghép cặp (mục tiêu +1,0 pp, α=0,05)",
            "",
            "| Phép so | Lượt chọn riêng | A đúng riêng | B đúng riêng | Bất đồng đúng/sai | Tỷ lệ bất đồng | Power hiện tại | N (giải tích) | N (mô phỏng 80%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in power_df.itertuples(index=False):
            lines.append(
                f"| {r.label} | {r.mean_only_a_selected:.1f} | {r.mean_n_only_a_correct:.1f} | {r.mean_n_only_b_correct:.1f} | "
                f"{r.mean_n_disagree_correctness:.1f} | {100.0 * r.p_disagree_correctness:.2f}% | "
                f"{100.0 * r.achieved_power_at_current_n:.1f}% | {r.analytical_n_for_target_power} | {r.sim_n_for_target_power} |"
            )

    if rq3_df is not None and not rq3_df.empty:
        lines.extend([
            "",
            "## RQ3 chi tiết qua mọi điều kiện (ngưỡng 10% khóa trên dev_cal, chỉ thời gian xử lý)",
            "",
            "| Điều kiện | Policy | Đúng kịp M0 (%) | Đúng kịp M15 (%) | Quota thực (%) | CNN/biển | Mean (ms) | P95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in rq3_df.itertuples(index=False):
            lines.append(
                f"| {r.condition} | {r.label} | {r.timely_acc_m0_pct:.2f} | {r.timely_acc_m15_pct:.2f} | "
                f"{r.actual_defer_rate_pct:.2f} | {r.cnn_passes_per_track:.3f} | {r.mean_ms:.3f} | {r.p95_ms:.3f} |"
            )

    if lighting_rq1_df is not None and not lighting_rq1_df.empty:
        lines.extend([
            "",
            "## Phân tích điều kiện ánh sáng thực tế: Ban ngày vs Ban đêm (ảnh gốc không làm mờ nhân tạo)",
            "",
            "| Ánh sáng | Router | N | Accuracy (%) | F0 (%) | Always Both (%) | Oracle (%) | Gap→Oracle (pp) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in lighting_rq1_df.itertuples(index=False):
            lines.append(
                f"| {r.lighting_condition} | {r.label} | {r.n_tracks_per_seed} | {r.mean_acc_pct:.2f} | "
                f"{r.mean_f0_acc_pct:.2f} | {r.mean_always_both_acc_pct:.2f} | {r.mean_oracle_acc_pct:.2f} | {r.mean_oracle_gap_pp:+.2f} |"
            )

    if lighting_boot_df is not None and not lighting_boot_df.empty:
        lines.extend([
            "",
            "### Bootstrap tương phản theo từng điều kiện ánh sáng",
            "",
            "| Ánh sáng | Phép so | Nhóm | TB (pp) | CI 95% (pp) | p_value |",
            "|---|---|---|---:|---|---:|",
        ])
        for r in lighting_boot_df[lighting_boot_df["router_a"].isin(["g1_roi", "g0"])].itertuples(index=False):
            lines.append(
                f"| {r.lighting_condition} | {r.label} | {r.family} | {r.mean_diff_pp:+.3f} | "
                f"[{r.ci_low_pp:+.3f}, {r.ci_high_pp:+.3f}] | {r.p_value:.4f} |"
            )

    if day_to_night_df is not None and not day_to_night_df.empty:
        lines.extend([
            "",
            "### Thử nghiệm chuyển miền thực tế: Huấn luyện & hiệu chỉnh trên Ban ngày → Kiểm tra trên Ban đêm",
            "",
            "| Chế độ đánh giá | Tập test | Router | N | Accuracy (%) | Quota thực (%) | Tăng ròng |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        for r in day_to_night_df.itertuples(index=False):
            lines.append(
                f"| {r.eval_regime} | {r.test_lighting} | {r.label} | {r.n_tracks_per_seed} | "
                f"{r.mean_acc_pct:.2f} | {r.mean_defer_rate_pct:.2f} | {r.mean_net_gain:+.1f} |"
            )

    if lighting_oracle_comp_df is not None and not lighting_oracle_comp_df.empty:
        lines.extend([
            "",
            "### So sánh suy giảm tự nhiên (Ngày vs Đêm) và nhiễu nhân tạo (Blur / Motion) ở cận Oracle",
            "",
            "| Điều kiện | Ánh sáng | Nguồn suy giảm | Router | Accuracy (%) | Oracle (%) | Gap→Oracle (pp) |",
            "|---|---|---|---|---:|---:|---:|",
        ])
        for r in lighting_oracle_comp_df[lighting_oracle_comp_df["router"].isin(["margin", "g0", "g1_roi"])].itertuples(index=False):
            lines.append(
                f"| {r.condition} | {r.lighting_condition} | {r.degradation_source} | {r.router} | "
                f"{r.router_acc_pct:.2f} | {r.oracle_acc_pct:.2f} | {r.oracle_gap_pp:+.2f} |"
            )

    if lighting_rq3_horizon_df is not None and not lighting_rq3_horizon_df.empty:
        lines.extend([
            "",
            "### RQ3 Online theo điều kiện ánh sáng thực tế (Ban ngày vs Ban đêm)",
            "",
            "| Ánh sáng | Chính sách | Trả lời F0 (%) | Đúng tại F0 (%) | Đúng đến F15 (%) | CNN/track | Mean (ms) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in lighting_rq3_horizon_df.itertuples(index=False):
            lines.append(
                f"| {r[0]} | {r[4]} | {r[6]:.2f} | {r[7]:.2f} | {r[8]:.2f} | {r[9]:.3f} | {r[10]:.3f} |"
            )

    lines.extend([
        "",
        "![Hình 1](figure1_dual_oracle_bounds.png)",
        "",
        "![Hình 2](figure2_timely_accuracy_cost.png)",
        "",
        "![Hình ổn định qua seed](figure_seed_stability_contrasts.png)",
        "",
        "![Đường cong trả lời sớm F0](figure_early_exit_tradeoff.png)",
    ])
    if has_lighting_figure:
        lines.extend([
            "",
            "![Ban ngày vs Ban đêm](figure_lighting_day_vs_night.png)",
        ])
    out_file = out_dir / "proposal_summary.md"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file
