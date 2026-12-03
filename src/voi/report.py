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
) -> pd.DataFrame:
    """Build Table 1 summarizing dataset inventory, pilot exclusion, 3-fold sizes, and ROI/crop correlation."""
    rows = [
        {"Mục": "Tổng số dòng Train.csv", "Giá trị": str(inventory_summary.get("train_csv_rows", 0)), "Ghi chú": "Đọc toàn bộ CSV"},
        {"Mục": "Số track duy nhất trước lọc", "Giá trị": str(inventory_summary.get("raw_unique_tracks", 0)), "Ghi chú": "Theo cặp (class_id, track_id)"},
        {"Mục": "Số track hợp lệ sau kiểm kê", "Giá trị": str(inventory_summary.get("valid_tracks", 0)), "Ghi chú": "Đủ F0/F15, ROI hợp lệ, không trùng ảnh"},
    ]
    for cat, cnt in sorted((inventory_summary.get("excluded_by_category") or {}).items()):
        rows.append({"Mục": f"Loại do {cat}", "Giá trị": str(cnt), "Ghi chú": "Kiểm kê trước chia fold"})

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
            "Mục": "Tương quan log(ROI) vs log(crop) trên pool",
            "Giá trị": f"Pearson={corr_pool['pearson_r']:.4f}, Spearman={corr_pool['spearman_r']:.4f}",
            "Ghi chú": f"N={corr_pool.get('n', len(manifest_df))}",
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


def write_proposal_summary(
    out_dir: Path,
    table1_df: pd.DataFrame,
    table2_df: pd.DataFrame,
    rq2_df: pd.DataFrame,
    rq3_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    meta: dict,
) -> Path:
    """Write concise Vietnamese proposal_summary.md covering Tables 1-2, H1 bootstrap, RQ2, and RQ3."""
    out_dir = Path(out_dir)
    lines = [
        "# Báo cáo kết quả thực nghiệm TAIMMA GTSRB (Proposal ngoài mẫu 3 fold)",
        "",
        f"- Chế độ: `{meta.get('run_mode')}` | Mốc đề xuất: `{meta.get('historical_commit_sha', '')}` | Code hiện tại: `{meta.get('current_git_sha', '')}`",
        f"- Seed chính: `{meta.get('primary_seed')}` | Fusion: `{meta.get('primary_fusion', 'mean')}` | Quota: `10%` | Bootstrap: `{meta.get('bootstrap_samples', 0):,}`",
        "",
        "## Bảng 1. Kiểm kê dữ liệu, tách pilot và chia 3 fold ngoài",
        "",
        "| Mục | Giá trị | Ghi chú |",
        "|---|---|---|",
    ]
    for r in table1_df.itertuples(index=False):
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} |")

    lines.extend([
        "",
        "## Bảng 2. Độ chính xác trên ảnh sạch ở cùng quota 10% (gộp theo số biển qua 3 fold)",
        "",
        "| Router | N | Lượt | Accuracy (%) | Sửa sai | Làm sai | Tăng ròng (g) | Δ vs Margin (pp) | Δ vs g0 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in table2_df.itertuples(index=False):
        lines.append(
            f"| {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8] or '-'} | {r[9] or '-'} |"
        )

    if boot_df is not None and not boot_df.empty:
        lines.extend([
            "",
            "## Kiểm định giả thuyết H1 và các tương phản phụ (Bootstrap ghép cặp theo biển)",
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
            "## RQ2. Hai cận Oracle trên cặp điều kiện cùng Frame-0",
            "",
            "| Cặp điều kiện | Router | Router (%) | Oracle chung (%) | Oracle riêng (%) | Khoảng cách→chung (pp) | Chung→riêng (pp) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in rq2_df.itertuples(index=False):
            lines.append(
                f"| {r.pair} | {r.router} | {r.acc_router_pct:.2f} | {r.acc_oracle_shared_pct:.2f} | "
                f"{r.acc_oracle_separate_pct:.2f} | {r.gap_router_to_shared_pp:+.2f} | {r.gap_shared_to_separate_pp:+.2f} |"
            )

    if rq3_df is not None and not rq3_df.empty:
        lines.extend([
            "",
            "## RQ3. Replay online theo ngưỡng 10% khóa trên dev_cal (chỉ thời gian xử lý)",
            "",
            "| Điều kiện | Policy | Đúng kịp M0 (%) | Đúng kịp M15 (%) | Quota thực (%) | CNN/biển | Mean (ms) | P95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in rq3_df.itertuples(index=False):
            lines.append(
                f"| {r.condition} | {r.label} | {r.timely_acc_m0_pct:.2f} | {r.timely_acc_m15_pct:.2f} | "
                f"{r.actual_defer_rate_pct:.2f} | {r.cnn_passes_per_track:.3f} | {r.mean_ms:.3f} | {r.p95_ms:.3f} |"
            )

    lines.extend([
        "",
        "![Hình 1](figure1_dual_oracle_bounds.png)",
        "",
        "![Hình 2](figure2_timely_accuracy_cost.png)",
    ])
    out_file = out_dir / "proposal_summary.md"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file
