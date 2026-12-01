import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def write_table(table, path):
    tmp = path.with_name("." + path.name + ".tmp")
    if path.suffix == ".parquet":
        table.to_parquet(tmp, index=False)
    else:
        table.to_csv(tmp, index=False)
    os.replace(tmp, path)


def paired(values, rng, samples):
    values = np.asarray(values, dtype=float)
    means = []
    for start in range(0, samples, 100):
        ids = rng.integers(0, len(values), size=(min(100, samples - start), len(values)))
        means.extend(values[ids].mean(axis=1))
    low, high = np.quantile(means, [.025, .975])
    sensitive = len(values) == 1 or np.any(np.sign(values.sum() - values) != np.sign(values.sum()))
    return float(values.mean()), float(low), float(high), bool(sensitive)


def reports(folder, tracks, cfg, status):
    write_table(tracks, folder / "track_results.parquet")
    rq1, rq2 = [], []
    for (seed, cond), block in tracks.groupby(["seed", "condition"]):
        rng = np.random.default_rng(seed)
        gate = block[block.policy.eq("gate")].set_index("track_id").sort_index()
        for name, rows in block.groupby("policy"):
            rows = rows.set_index("track_id").loc[gate.index]
            diff = gate.correct.astype(int) - rows.correct.astype(int)
            gain, lo, hi, sensitive = paired(100 * diff, rng, cfg["bootstrap_samples"])
            time, tlo, thi, _ = paired(gate.latency_ms - rows.latency_ms, rng, cfg["bootstrap_samples"])
            net, nlo, nhi, _ = paired(gate.utility - rows.utility, rng, cfg["bootstrap_samples"])
            shared = dict(seed=seed, condition=cond, policy=name, tracks=len(rows))
            rq1.append(dict(**shared, acquisitions=int(rows.acquire.sum()), changed=int(rows.changed.sum()),
                            acquired_mean_v=rows.loc[rows.acquire, "v"].mean(),
                            accuracy=rows.correct.mean(), gate_minus_policy_pp=gain, ci_low_pp=lo,
                            ci_high_pp=hi, leave_one_out_sign_sensitive=sensitive,
                            gate_minus_policy_utility=net, utility_ci_low=nlo, utility_ci_high=nhi))
            rq2.append(dict(**shared, accuracy=rows.correct.mean(), mean_ms=rows.latency_ms.mean(),
                            p50_ms=rows.latency_ms.median(), p95_ms=rows.latency_ms.quantile(.95),
                            read15=int(rows.n_read15.sum()), quality=int(rows.n_quality.sum()),
                            gate_minus_policy_ms=time, ci_low_ms=tlo, ci_high_ms=thi))
    rq1, rq2 = pd.DataFrame(rq1), pd.DataFrame(rq2)
    write_table(rq1, folder / "rq1.csv")
    write_table(rq2, folder / "rq2.csv")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, group in rq2.groupby("policy"):
        ax.scatter(group.mean_ms, 100 * group.accuracy, label=name)
    ax.set(xlabel="Online latency, batch 1 (ms/track)", ylabel="Accuracy (%)")
    ax.legend()
    fig.savefig(folder / "accuracy_latency.png", dpi=150)
    plt.close(fig)
    text = ["# VOI-Defer", "", status, "",
            "Mỗi dòng dưới đây so sánh gate với window trên cùng các track.",
            "Δ dương tương ứng gate đúng nhiều hơn (điểm %) hoặc mất nhiều thời gian hơn (ms).",
            "", "| Seed | Điều kiện | Track | Δ điểm % [CI 95%] | Δ ms [CI 95%] | Nhạy bỏ 1 track |",
            "|---:|---|---:|---|---|---|"]
    for r in rq1[rq1.policy.eq("window")].itertuples():
        t = rq2[(rq2.seed == r.seed) & (rq2.condition == r.condition) & rq2.policy.eq("window")].iloc[0]
        text.append(f"| {r.seed} | {r.condition} | {r.tracks} | {r.gate_minus_policy_pp:.2f} "
                    f"[{r.ci_low_pp:.2f}, {r.ci_high_pp:.2f}] | {t.gate_minus_policy_ms:.3f} "
                    f"[{t.ci_low_ms:.3f}, {t.ci_high_ms:.3f}] | {'có' if r.leave_one_out_sign_sensitive else 'không'} |")
    (folder / "summary.md").write_text("\n".join(text) + "\n")
