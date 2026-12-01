"""Immutable dev_cal-calibrated rules; every online decision uses a single track."""
import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

source = Path(__file__).resolve().parents[2] / "third_party/window_early_exit/cascade_utils.py"
spec = importlib.util.spec_from_file_location("voi_upstream_cascade", source)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)
STRATEGIES = upstream.STRAT_FUNCS


def hash_score(seed, condition, track_id, tag=""):
    """Deterministic per-(seed, condition, track_id, tag) score in [0, 1) for stateless random rules."""
    digest_bytes = hashlib.sha256(f"{seed}|{condition}|{track_id}|{tag}".encode()).digest()
    return int.from_bytes(digest_bytes[:8], "big") / float(1 << 64)


@dataclass(frozen=True)
class Rule:
    name: str
    family: str = "acquire2"
    cutoff: float = 0.0
    tie_id: str = ""
    center: float = 0.0
    enabled: bool = True
    defer_cutoff: float | None = None
    seed: int = 0
    tag: str = ""

    def uses_frame15_only(self):
        return self.name == "frame15"

    def buy(self, x, track, routers, condition=""):
        if self.family in ("fixed", "defer1") or self.name in ("ridge_basic", "g0_roi"):
            return False
        if self.name == "always_acquire":
            return True
        if not self.enabled:
            return False
        if self.name in ("gate", "gate_no_qcost", "gate_rq2"):
            score = float(routers.gate.predict(x)[0])
            chosen = score >= self.cutoff
            return bool(chosen and (score != self.cutoff or track <= self.tie_id))
        if self.name == "random_acquire":
            score = hash_score(self.seed, condition, track, self.tag)
            chosen = score >= self.cutoff
            return bool(chosen and (score != self.cutoff or track <= self.tie_id))
        if self.name in ("single", "window"):
            confidence = float(x[0, 0])
            score = -confidence if self.name == "single" else -abs(confidence - self.center)
            value = confidence if self.name == "single" else abs(confidence - self.center)
            t = torch.tensor([value], dtype=torch.float64)
            args = ({"confidence": t}, torch.zeros_like(t), torch.ones_like(t))
            if self.name == "single":
                chosen = STRATEGIES["single_threshold_strategy"](*args, threshold=-self.cutoff).item()
            else:
                chosen = STRATEGIES["window_threshold_strategy"](*args, window=[0, -self.cutoff]).item()
            return bool(chosen and (score != self.cutoff or track <= self.tie_id))
        raise ValueError(f"Unknown buy policy: {self.name}")

    def defer(self, x, q, log_roi_area, track, routers, bought, condition=""):
        if self.name == "frame0":
            return False
        if self.name in ("frame15", "always_both"):
            return True
        if self.name == "confidence":
            if not self.enabled:
                return False
            confidence = float(x[0, 0])
            score = -confidence
            t = torch.tensor([confidence], dtype=torch.float64)
            args = ({"confidence": t}, torch.zeros_like(t), torch.ones_like(t))
            chosen = STRATEGIES["single_threshold_strategy"](*args, threshold=-self.cutoff).item()
            return bool(chosen and (score != self.cutoff or track <= self.tie_id))
        if self.name == "entropy":
            if not self.enabled:
                return False
            score = float(x[0, 2])
            return bool(score > self.cutoff or (score == self.cutoff and track <= self.tie_id))
        if self.name == "mlp_u":
            if not self.enabled:
                return False
            score = float(routers.mlp_u.predict(x)[0])
            return bool(score > self.cutoff or (score == self.cutoff and track <= self.tie_id))
        if self.name == "random_defer":
            if not self.enabled:
                return False
            score = hash_score(self.seed, condition, track, self.tag)
            return bool(score > self.cutoff or (score == self.cutoff and track <= self.tie_id))
        if self.name == "g0_roi":
            thr = routers.defer_cost if self.defer_cutoff is None else self.defer_cutoff
            features = np.column_stack((x, np.array([[float(log_roi_area)]], dtype=np.float64)))
            return bool(float(routers.g1_roi.predict(features)[0]) > thr)
        if self.name == "ridge_basic" or self.family == "acquire2":
            thr = routers.defer_cost if self.defer_cutoff is None else self.defer_cutoff
            if bought:
                val = float(routers.g1.predict(np.column_stack((x, q[None, :])))[0])
            else:
                val = float(routers.g0.predict(x)[0])
            return bool(val > thr)
        raise ValueError(f"Unknown defer policy: {self.name}")


def budget_rule(name, scores, ids, k, center=0.0, floor=-np.inf, family="acquire2",
                defer_cutoff=None, seed=0, tag=""):
    # A track can occur under several corruptions. Keep equal (score, track)
    # blocks together, so deploying the scalar rule cannot overspend on dev_cal.
    order = sorted(zip(scores, ids), key=lambda a: (-a[0], a[1]))
    count = min(k, sum(score > floor for score, _ in order))
    while 0 < count < len(order) and order[count - 1] == order[count]:
        count -= 1
    if count == 0:
        return Rule(name=name, family=family, enabled=False, defer_cutoff=defer_cutoff, seed=seed, tag=tag)
    cutoff, tie = order[count - 1]
    return Rule(name=name, family=family, cutoff=float(cutoff), tie_id=str(tie),
                center=float(center), enabled=True, defer_cutoff=defer_cutoff, seed=seed, tag=tag)


def selected(rule, scores, ids):
    return rule.enabled & ((scores > rule.cutoff) | ((scores == rule.cutoff) & (ids <= rule.tie_id)))


def offline_outcomes(rule, df, routers, seed=0):
    """Vectorized offline simulation matching Rule.buy() and Rule.defer() on df."""
    ids = df.track_id.to_numpy()
    conf = df.max_prob.to_numpy()
    n = len(df)
    if rule.family in ("fixed", "defer1") or rule.name in ("ridge_basic", "g0_roi"):
        buy = np.zeros(n, dtype=bool)
    elif rule.name == "always_acquire":
        buy = np.ones(n, dtype=bool)
    elif rule.name in ("gate", "gate_no_qcost", "gate_rq2"):
        buy = selected(rule, df.gate.to_numpy(), ids)
    elif rule.name == "single":
        buy = selected(rule, -conf, ids)
    elif rule.name == "window":
        buy = selected(rule, -np.abs(conf - rule.center), ids)
    elif rule.name == "random_acquire":
        scores = np.array([hash_score(rule.seed, c, t, rule.tag)
                           for c, t in zip(df.condition, df.track_id)], dtype=np.float64)
        buy = selected(rule, scores, ids)
    else:
        raise ValueError(f"Unknown buy policy: {rule.name}")

    thr = routers.defer_cost if rule.defer_cutoff is None else rule.defer_cutoff
    if rule.name == "frame0":
        defer = np.zeros(n, dtype=bool)
    elif rule.name in ("frame15", "always_both"):
        defer = np.ones(n, dtype=bool)
    elif rule.name == "confidence":
        defer = selected(rule, -conf, ids)
    elif rule.name == "entropy":
        defer = selected(rule, df.norm_entropy.to_numpy(), ids)
    elif rule.name == "mlp_u":
        defer = selected(rule, df.mlp_u.to_numpy(), ids)
    elif rule.name == "random_defer":
        scores = np.array([hash_score(rule.seed, c, t, rule.tag)
                           for c, t in zip(df.condition, df.track_id)], dtype=np.float64)
        defer = selected(rule, scores, ids)
    elif rule.name == "g0_roi":
        defer = df.g1_roi.to_numpy() > thr
    elif rule.name == "ridge_basic" or rule.family == "acquire2":
        defer = np.where(buy, df.g1.to_numpy(), df.g0.to_numpy()) > thr
    else:
        raise ValueError(f"Unknown defer policy: {rule.name}")

    if rule.uses_frame15_only():
        pred = df.p15.to_numpy()
    else:
        pred = np.where(defer, df.pf.to_numpy(), df.p0.to_numpy())
    return buy, defer, pred


def oracle_under_cost_budget(dev_cal, costs_ms, conf_defer_mask, lam=0.0):
    """Exact 0-1 oracle choosing between d0 and d1 per row under Confidence total cost budget."""
    d0 = dev_cal.d0.to_numpy().astype(bool)
    d1 = dev_cal.d1.to_numpy().astype(bool)
    gain = dev_cal.gain.to_numpy().astype(int)
    p0 = dev_cal.p0.to_numpy()
    pf = dev_cal.pf.to_numpy()
    y = dev_cal.class_id.to_numpy()

    delta_acc = (d1.astype(int) - d0.astype(int)) * gain
    cost0 = float(costs_ms["gate"]) + d0.astype(float) * float(costs_ms["defer"])
    cost1 = float(costs_ms["gate"]) + float(costs_ms["quality"]) + d1.astype(float) * float(costs_ms["defer"])
    delta_cost = cost1 - cost0
    b_conf = float(np.asarray(conf_defer_mask, dtype=bool).sum() * float(costs_ms["defer"]))

    z = (delta_acc > 0) & (delta_cost <= 0)
    total_cost = float(cost0.sum() + delta_cost[z].sum())

    if total_cost > b_conf:
        neutral = np.where((~z) & (delta_acc == 0) & (delta_cost < 0))[0]
        for idx in neutral[np.argsort(delta_cost[neutral])]:
            if total_cost <= b_conf:
                break
            z[idx] = True
            total_cost += float(delta_cost[idx])
        if total_cost > b_conf:
            harmful = np.where((~z) & (delta_acc < 0) & (delta_cost < 0))[0]
            for idx in harmful[np.argsort(delta_cost[harmful])]:
                if total_cost <= b_conf:
                    break
                z[idx] = True
                total_cost += float(delta_cost[idx])

    rem = b_conf - total_cost
    if rem > 0:
        pos = np.where((~z) & (delta_acc > 0) & (delta_cost > 0))[0]
        for idx in pos[np.argsort(delta_cost[pos])]:
            if delta_cost[idx] <= rem + 1e-12:
                z[idx] = True
                rem -= float(delta_cost[idx])
                total_cost += float(delta_cost[idx])

    feasible = bool(total_cost <= b_conf + 1e-9)
    oracle_defer = np.where(z, d1, d0)
    oracle_acc = float(np.mean(np.where(oracle_defer, pf, p0) == y))
    g0_acc = float(np.mean(np.where(d0, pf, p0) == y))
    conf_acc = float(np.mean(np.where(np.asarray(conf_defer_mask, dtype=bool), pf, p0) == y))
    q_util_cost = float(lam) * float(costs_ms["quality"])

    disagree = dev_cal[dev_cal.d0 != dev_cal.d1]
    if len(disagree):
        track_v = disagree.groupby("track_id")["v"].mean()
        indep_disagree = int(len(track_v))
        n_v_pos = int((track_v > 0).sum())
        n_v_neg = int((track_v < 0).sum())
    else:
        indep_disagree = n_v_pos = n_v_neg = 0

    n = max(1, len(dev_cal))
    gain_vs_g0 = 100.0 * (oracle_acc - g0_acc)
    gain_vs_conf = 100.0 * (oracle_acc - conf_acc)
    oracle = {
        "dev_rows": int(len(dev_cal)),
        "dev_acquisitions": int(z.sum()),
        "conf_defer_count": int(np.asarray(conf_defer_mask, dtype=bool).sum()),
        "conf_cost_ms": b_conf,
        "oracle_cost_ms": float(total_cost),
        "oracle_feasible": feasible,
        "oracle_accuracy_gain_vs_g0_pp": gain_vs_g0,
        "oracle_accuracy_gain_vs_conf_pp": gain_vs_conf,
        "oracle_accuracy_gain_pp": max(gain_vs_g0, gain_vs_conf),
        "disagreement": float((d0 != d1).mean()),
        "independent_disagreement_tracks": indep_disagree,
        "n_v_pos": n_v_pos,
        "n_v_neg": n_v_neg,
        "oracle_net_gain": float(np.maximum(0.0, dev_cal.v.to_numpy() - q_util_cost)[z].sum() / n)
        if z.any() else 0.0,
        "oracle_cost_is_profile_estimate": True,
    }
    return oracle, z


def _calibrate_window(dev_cal, ids, conf, k, q_cost):
    windows = []
    for center in np.quantile(conf, np.linspace(0, 1, 21)):
        scores = -np.abs(conf - center)
        rule = budget_rule("window", scores, ids, k, center=center, family="acquire2")
        mask = selected(rule, scores, ids)
        windows.append((float(np.sum((dev_cal.v.to_numpy() - q_cost) * mask)), rule))
    return max(windows, key=lambda cand: cand[0])[1]


def _calibrate_gate_rq2(dev_cal, routers, costs_ms, conf_extra_ms):
    ids = dev_cal.track_id.to_numpy()
    gate_scores = dev_cal.gate.to_numpy()
    g0 = dev_cal.g0.to_numpy()
    g1 = dev_cal.g1.to_numpy()
    p0 = dev_cal.p0.to_numpy()
    pf = dev_cal.pf.to_numpy()
    y = dev_cal.class_id.to_numpy()
    q_cost = routers.lam * float(costs_ms["quality"])
    n = len(dev_cal)

    k_candidates = sorted({
        0,
        int(round(n * 0.05)),
        int(round(n * 0.10)),
        int(round(n * 0.15)),
        int(round(n * 0.25)),
        int(round(n * 0.50)),
        n,
    })

    def search(thr_list):
        best_feasible = None
        best_feasible_rule = None
        min_cost_key = None
        min_cost_rule = None
        for k_cand in k_candidates:
            cand_base = budget_rule("gate_rq2", gate_scores, ids, k_cand, floor=q_cost, family="acquire2")
            acq = selected(cand_base, gate_scores, ids)
            base_g = np.where(acq, g1, g0)
            acq_ms = float(acq.mean()) * float(costs_ms["quality"])
            for thr in thr_list:
                defer = base_g > float(thr)
                est_extra = float(costs_ms["gate"]) + acq_ms + float(defer.mean()) * float(costs_ms["defer"])
                acc = float(np.mean(np.where(defer, pf, p0) == y))
                util = acc - routers.lam * est_extra
                rule = Rule(
                    name="gate_rq2",
                    family="acquire2",
                    cutoff=cand_base.cutoff,
                    tie_id=cand_base.tie_id,
                    enabled=cand_base.enabled,
                    defer_cutoff=float(thr),
                )
                min_key = (est_extra, -acc, -util)
                if min_cost_key is None or min_key < min_cost_key:
                    min_cost_key = min_key
                    min_cost_rule = rule
                if est_extra <= conf_extra_ms + 1e-12:
                    key = (acc, util, -est_extra)
                    if best_feasible is None or key > best_feasible:
                        best_feasible = key
                        best_feasible_rule = rule
        return best_feasible_rule, min_cost_rule

    # First pass: strictly preserve routers.defer_cost so gate's VOI labels remain aligned.
    exact_rule, _ = search([float(routers.defer_cost)])
    if exact_rule is not None:
        return exact_rule, False

    # Fallback: tighten defer threshold >= routers.defer_cost if fixed threshold cannot fit budget.
    quantiles = np.quantile(np.concatenate([g0, g1]), np.linspace(0, 1, 41))
    tight_thrs = [float(t) for t in quantiles if float(t) >= float(routers.defer_cost) - 1e-12]
    tight_thrs.append(float(np.max(np.maximum(g0, g1)) + 1.0))
    thr_candidates = np.unique([float(routers.defer_cost), *tight_thrs])
    fb_rule, min_rule = search(thr_candidates)
    return (fb_rule if fb_rule is not None else min_rule), True


def calibrate(dev_cal, cfg, routers, costs_ms, seed):
    ids = dev_cal.track_id.to_numpy()
    conf = dev_cal.max_prob.to_numpy()
    q_cost = routers.lam * float(costs_ms["quality"])

    # RQ1 rules: matched acquisition count under acquire_budget (default 10%).
    k_acq = int(len(dev_cal) * cfg["acquire_budget"])
    gate = budget_rule("gate", dev_cal.gate.to_numpy(), ids, k_acq, floor=q_cost, family="acquire2")
    k_matched = int(selected(gate, dev_cal.gate.to_numpy(), ids).sum())

    single = budget_rule("single", -conf, ids, k_matched, family="acquire2")
    window = _calibrate_window(dev_cal, ids, conf, k_matched, q_cost)
    rand_acq_scores = np.array([hash_score(seed, c, t, "acquire")
                                for c, t in zip(dev_cal.condition, dev_cal.track_id)], dtype=np.float64)
    random_acquire = budget_rule("random_acquire", rand_acq_scores, ids, k_matched,
                                 family="acquire2", seed=seed, tag="acquire")
    gate_no_qcost = budget_rule("gate_no_qcost", dev_cal.gate.to_numpy(), ids, k_acq,
                                floor=-np.inf, family="acquire2")

    # RQ2 rules: matched to Confidence at defer_budget (default 10%).
    k_def = min(len(dev_cal), max(1, int(round(len(dev_cal) * cfg["defer_budget"])))) if len(dev_cal) else 0
    confidence = budget_rule("confidence", -conf, ids, k_def, family="defer1")
    entropy = budget_rule("entropy", dev_cal.norm_entropy.to_numpy(), ids, k_def, family="defer1")
    mlp_u = budget_rule("mlp_u", dev_cal.mlp_u.to_numpy(), ids, k_def, family="defer1")
    rand_def_scores = np.array([hash_score(seed, c, t, "defer")
                                for c, t in zip(dev_cal.condition, dev_cal.track_id)], dtype=np.float64)
    random_defer = budget_rule("random_defer", rand_def_scores, ids, k_def,
                               family="defer1", seed=seed, tag="defer")

    conf_defer_mask = selected(confidence, -conf, ids)
    conf_extra_ms = float(conf_defer_mask.mean() * float(costs_ms["defer"]))
    gate_rq2, used_fallback = _calibrate_gate_rq2(dev_cal, routers, costs_ms, conf_extra_ms)

    rules = [
        Rule("frame0", family="fixed"),
        Rule("frame15", family="fixed"),
        Rule("always_both", family="fixed"),
        confidence,
        entropy,
        Rule("ridge_basic", family="defer1"),
        mlp_u,
        random_defer,
        Rule("g0_roi", family="defer1"),
        Rule("always_acquire", family="acquire2"),
        single,
        window,
        random_acquire,
        gate_no_qcost,
        gate,
        gate_rq2,
    ]
    oracle, _ = oracle_under_cost_budget(dev_cal, costs_ms, conf_defer_mask, lam=routers.lam)
    oracle["conf_extra_ms"] = conf_extra_ms
    oracle["rq2_used_defer_fallback"] = bool(used_fallback)
    return rules, oracle


def _defer_cutoff_for_budget(scores, k_def):
    """Scalar strict threshold `>` selecting at most `k_def` items without splitting ties."""
    order = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if len(order) == 0 or k_def <= 0:
        return float(order[0] + 1.0) if len(order) else 0.0
    if k_def >= len(order):
        return float(order[-1] - 1.0)
    count = int(k_def)
    while count > 0 and order[count - 1] == order[count]:
        count -= 1
    if count == 0:
        return float(order[0] + 1.0)
    return float(0.5 * (order[count - 1] + order[count]))


def rq2_deferral_curve(dev_cal, eval_df, cfg, routers, costs_ms, seed):
    """Cache-based RQ2 deferral curve across budgets (aligned with Jitkrittum et al., 2023)."""
    from .data import CONDITIONS

    ids_cal = dev_cal.track_id.to_numpy()
    conf_cal = dev_cal.max_prob.to_numpy()
    q_cost = routers.lam * float(costs_ms["quality"])
    k_acq = int(len(dev_cal) * float(cfg.get("acquire_budget", 0.10)))
    rand_def_cal = np.array([hash_score(seed, c, t, "defer")
                             for c, t in zip(dev_cal.condition, dev_cal.track_id)], dtype=np.float64)
    gate_acq = budget_rule("gate", dev_cal.gate.to_numpy(), ids_cal, k_acq, floor=q_cost, family="acquire2")
    gate_acq_mask = selected(gate_acq, dev_cal.gate.to_numpy(), ids_cal)
    gate_scores_cal = np.where(gate_acq_mask, dev_cal.g1.to_numpy(), dev_cal.g0.to_numpy())

    id_conds = set(CONDITIONS.keys())
    eval_blocks = [(str(c), b) for c, b in eval_df.groupby("condition")]
    id_only = eval_df[eval_df.condition.isin(id_conds)]
    if id_only.condition.nunique() >= 2:
        eval_blocks.append(("id_pooled", id_only))

    rows = []
    for budget in cfg.get("sensitivity_budgets", [0.05, 0.10, 0.15, 0.25]):
        k_def = min(len(dev_cal), max(1, int(round(len(dev_cal) * float(budget))))) if len(dev_cal) else 0
        candidates = [
            budget_rule("confidence", -conf_cal, ids_cal, k_def, family="defer1"),
            budget_rule("entropy", dev_cal.norm_entropy.to_numpy(), ids_cal, k_def, family="defer1"),
            budget_rule("mlp_u", dev_cal.mlp_u.to_numpy(), ids_cal, k_def, family="defer1"),
            budget_rule("random_defer", rand_def_cal, ids_cal, k_def, family="defer1", seed=seed, tag="defer"),
            Rule("ridge_basic", family="defer1",
                 defer_cutoff=_defer_cutoff_for_budget(dev_cal.g0.to_numpy(), k_def)),
            Rule("g0_roi", family="defer1",
                 defer_cutoff=_defer_cutoff_for_budget(dev_cal.g1_roi.to_numpy(), k_def)),
            Rule("always_acquire", family="acquire2",
                 defer_cutoff=_defer_cutoff_for_budget(dev_cal.g1.to_numpy(), k_def)),
            Rule("gate", family="acquire2", cutoff=gate_acq.cutoff, tie_id=gate_acq.tie_id,
                 enabled=gate_acq.enabled, defer_cutoff=_defer_cutoff_for_budget(gate_scores_cal, k_def)),
        ]
        for cond, block in eval_blocks:
            y = block.class_id.to_numpy()
            for rule in candidates:
                buy, defer, pred = offline_outcomes(rule, block, routers, seed)
                correct = pred == y
                cost_ms = (
                    (float(costs_ms["gate"]) if rule.name == "gate" else 0.0)
                    + buy.astype(float) * float(costs_ms["quality"])
                    + defer.astype(float) * float(costs_ms["defer"])
                )
                utility = correct.astype(float) - routers.lam * cost_ms
                rows.append({
                    "seed": int(seed),
                    "budget": float(budget),
                    "condition": cond,
                    "policy": rule.name,
                    "tracks": int(block.track_id.nunique()),
                    "rows": int(len(block)),
                    "acquisitions": int(buy.sum()),
                    "defers": int(defer.sum()),
                    "defer_rate": float(defer.mean()),
                    "accuracy": float(correct.mean()),
                    "est_extra_ms": float(cost_ms.mean()),
                    "mean_utility": float(utility.mean()),
                })
    return pd.DataFrame(rows)


def rq1_sensitivity(dev_cal, eval_df, cfg, routers, costs_ms, seed):
    """Cache-based RQ1 sensitivity across configured acquisition budgets (e.g. 5/10/15/25%)."""
    ids_cal = dev_cal.track_id.to_numpy()
    conf_cal = dev_cal.max_prob.to_numpy()
    q_cost = routers.lam * float(costs_ms["quality"])
    rand_cal = np.array([hash_score(seed, c, t, "acquire")
                         for c, t in zip(dev_cal.condition, dev_cal.track_id)], dtype=np.float64)
    rows = []
    for budget in cfg.get("sensitivity_budgets", [0.05, 0.10, 0.15, 0.25]):
        k_acq = int(len(dev_cal) * float(budget))
        gate = budget_rule("gate", dev_cal.gate.to_numpy(), ids_cal, k_acq, floor=q_cost, family="acquire2")
        k_matched = int(selected(gate, dev_cal.gate.to_numpy(), ids_cal).sum())
        candidates = [
            gate,
            budget_rule("gate_no_qcost", dev_cal.gate.to_numpy(), ids_cal, k_acq, floor=-np.inf, family="acquire2"),
            budget_rule("single", -conf_cal, ids_cal, k_matched, family="acquire2"),
            _calibrate_window(dev_cal, ids_cal, conf_cal, k_matched, q_cost),
            budget_rule("random_acquire", rand_cal, ids_cal, k_matched, family="acquire2", seed=seed, tag="acquire"),
        ]
        for cond, block in eval_df.groupby("condition"):
            y = block.class_id.to_numpy()
            d0 = block.d0.to_numpy()
            v = block.v.to_numpy()
            for rule in candidates:
                buy, defer, pred = offline_outcomes(rule, block, routers, seed)
                correct = pred == y
                cost_ms = (
                    (float(costs_ms["gate"]) if rule.name in ("gate", "gate_no_qcost") else 0.0)
                    + buy.astype(float) * float(costs_ms["quality"])
                    + defer.astype(float) * float(costs_ms["defer"])
                )
                utility = correct.astype(float) - routers.lam * cost_ms
                rows.append({
                    "seed": int(seed),
                    "budget": float(budget),
                    "condition": cond,
                    "policy": rule.name,
                    "tracks": int(len(block)),
                    "acquisitions": int(buy.sum()),
                    "defers": int(defer.sum()),
                    "changed": int((defer != d0).sum()),
                    "acquired_mean_v": float(v[buy].mean()) if buy.any() else np.nan,
                    "accuracy": float(correct.mean()),
                    "mean_utility": float(utility.mean()),
                })
    return pd.DataFrame(rows)
