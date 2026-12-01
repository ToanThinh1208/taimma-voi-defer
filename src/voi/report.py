import os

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
