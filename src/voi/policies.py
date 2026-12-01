"""Immutable dev-calibrated rules; every online decision uses a single track."""
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

source = Path(__file__).resolve().parents[2] / "third_party/window_early_exit/cascade_utils.py"
spec = importlib.util.spec_from_file_location("voi_upstream_cascade", source)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)
STRATEGIES = upstream.STRAT_FUNCS


@dataclass(frozen=True)
class Rule:
    name: str
    cutoff: float = 0
    tie_id: str = ""
    center: float = 0
    enabled: bool = True

    def buy(self, x, track, models):
        if self.name == "g0":
            return False
        if self.name == "g1":
            return True
        if self.name in ("gate", "mlp"):
            score = float(getattr(models, self.name).predict(x)[0])
            chosen = self.enabled and score >= self.cutoff
        else:
            if not self.enabled:
                return False
            confidence = 1 - x[0, 0]
            score = -confidence if self.name == "single" else -abs(confidence - self.center)
            # Use the vendor's inclusive boundary in score space. For a window,
            # distance from its centre avoids rounding when reconstructing endpoints.
            value = confidence if self.name == "single" else abs(confidence - self.center)
            t = torch.tensor([value], dtype=torch.float64)
            args = ({"confidence": t}, torch.zeros_like(t), torch.ones_like(t))
            if self.name == "single":
                chosen = STRATEGIES["single_threshold_strategy"](*args, threshold=-self.cutoff).item()
            else:
                chosen = STRATEGIES["window_threshold_strategy"](*args, window=[0, -self.cutoff]).item()
        return bool(chosen and (score != self.cutoff or track <= self.tie_id))


def budget_rule(name, scores, ids, k, center=0, floor=-np.inf):
    # A track can occur under several corruptions. Keep equal (score, track)
    # blocks together, so deploying the scalar rule cannot overspend on dev.
    order = sorted(zip(scores, ids), key=lambda a: (-a[0], a[1]))
    count = min(k, sum(score > floor for score, _ in order))
    while 0 < count < len(order) and order[count - 1] == order[count]:
        count -= 1
    if count == 0:
        return Rule(name, enabled=False)
    cutoff, tie = order[count - 1]
    return Rule(name, float(cutoff), str(tie), float(center))


def selected(rule, scores, ids):
    return rule.enabled & ((scores > rule.cutoff) | ((scores == rule.cutoff) & (ids <= rule.tie_id)))


def calibrate(dev, cfg, quality_cost):
    ids, conf = dev.track_id.to_numpy(), 1 - dev.u.to_numpy()
    k = int(len(dev) * cfg["acquire_budget"])
    gate = budget_rule("gate", dev.gate, ids, k, floor=quality_cost)
    k = int(selected(gate, dev.gate.to_numpy(), ids).sum())
    single = budget_rule("single", -conf, ids, k)
    windows = []
    for center in np.quantile(conf, np.linspace(0, 1, 21)):
        scores = -np.abs(conf - center)
        rule = budget_rule("window", scores, ids, k, center)
        mask = selected(rule, scores, ids)
        windows.append((np.sum((dev.v.to_numpy() - quality_cost) * mask), rule))
    window = max(windows, key=lambda candidate: candidate[0])[1]
    rules = [Rule("g0"), Rule("g1"), single, window, budget_rule("mlp", dev.mlp, ids, k), gate]
    # An offline upper bound on accuracy uplift vs g0 for at most k upgrades.
    delta = (dev.d1.astype(int) - dev.d0.astype(int)) * dev.gain
    budget = int(len(dev) * cfg["acquire_budget"])
    ceiling = float(min(budget, int((delta > 0).sum())) / len(dev))
    oracle = {"dev_rows": len(dev), "dev_acquisitions": k, "budget_cap": budget, "disagreement": float((dev.d0 != dev.d1).mean()),
              "oracle_accuracy_gain_pp": 100 * ceiling,
              "oracle_net_gain": float(np.maximum(0, np.sort(dev.v - quality_cost)[::-1][:budget]).sum() / len(dev))}
    return rules, oracle
