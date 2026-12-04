from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from .backbone import sync, transform
from .data import extract_row_bbox, quality, read_image
from .fusion import fuse_logits_np
from .policies import offline_outcomes
from .routers import CHEAP, cheap, ridge, ridge_gate, ridge_interact


@dataclass(frozen=True)
class TrackPaths:
    track_id: str
    frame0: str
    frame15: str
    log_roi_area: float
    condition: str = ""
    tie_break_key: str = ""
    log_crop_area: float = 0.0
    f0_bbox: tuple[float, float, float, float] | None = None
    f15_bbox: tuple[float, float, float, float] | None = None


def _row_bbox(row, frame: int):
    attr = f"f{int(frame)}_bbox"
    val = getattr(row, attr, None)
    if val is not None:
        return val
    return extract_row_bbox(row, frame)


class Online:
    def __init__(self, root, model, device, cfg):
        self.root, self.model, self.device, self.cfg = root, model, device, cfg
        self.convert = transform(cfg)
        self.window = int(cfg.get("local_contrast_window", 7))

    def read(self, name, mode, bbox=None):
        return read_image(self.root / name, mode, self.cfg, bbox=bbox)

    def infer(self, images):
        x = torch.stack([self.convert(im) for im in images]).to(self.device)
        return self.model(x).cpu().numpy()

    @torch.inference_mode()
    def track(self, row, modes, rule=None, routers=None, forced=None):
        sync(self.device)
        start = perf_counter_ns()
        if forced is None and rule is not None and rule.uses_frame15_only():
            second = self.read(row.frame15, modes[1], bbox=_row_bbox(row, 15))
            logits = self.infer([second])[0]
            pred = int(logits.argmax())
            sync(self.device)
            return {
                "prediction": pred,
                "acquire": False,
                "defer": True,
                "n_quality": 0,
                "n_read15": 1,
                "n_cnn_passes": 1,
                "latency_ms": (perf_counter_ns() - start) / 1e6,
            }

        img = self.read(row.frame0, modes[0], bbox=_row_bbox(row, 0))
        logits = self.infer([img])[0]
        x = cheap(logits)
        n_quality = n_read15 = 0
        q = None
        if forced is None:
            buy = rule.buy(x, row.track_id, routers, getattr(row, "condition", ""))
        else:
            buy, defer, gate_probe, router_probe = forced
            if gate_probe is not None:
                gate_probe.predict(x)
        if buy:
            q = quality(img, row.log_roi_area, self.window)
            n_quality += 1
        if forced is None:
            defer = rule.defer(
                x, q, row.log_roi_area, row.track_id, routers, buy,
                getattr(row, "condition", ""),
                tie_key=getattr(row, "tie_break_key", None) or None,
                log_crop_area=getattr(row, "log_crop_area", 0.0),
                logits0=logits,
            )
        else:
            if router_probe is not None:
                feat = np.column_stack((x, q[None, :])) if buy else x
                router_probe.predict(feat)
        if defer:
            second = self.read(row.frame15, modes[1], bbox=_row_bbox(row, 15))
            n_read15 += 1
            logits15 = self.infer([second])[0]
            f_mode = rule.fusion_mode if rule is not None else "mean"
            f_tau = rule.fusion_tau if rule is not None else 2.0
            logits = fuse_logits_np(logits, logits15, mode=f_mode, tau=f_tau)
        pred = int(logits.argmax())
        sync(self.device)
        return {
            "prediction": pred,
            "acquire": bool(buy),
            "defer": bool(defer),
            "n_quality": n_quality,
            "n_read15": n_read15,
            "n_cnn_passes": 1 + n_read15,
            "latency_ms": (perf_counter_ns() - start) / 1e6,
        }

    @torch.inference_mode()
    def throughput(self, rows, modes, rule, routers):
        # Chronometer includes loading, host/device transfer and partial final batch.
        sync(self.device)
        start = perf_counter_ns()
        for k in range(0, len(rows), 32):
            chunk = rows[k:k + 32]
            if rule.uses_frame15_only():
                images = [self.read(r.frame15, modes[1], bbox=_row_bbox(r, 15)) for r in chunk]
                self.infer(images).argmax(1)
                continue
            images = [self.read(r.frame0, modes[0], bbox=_row_bbox(r, 0)) for r in chunk]
            logits = self.infer(images)
            take = []
            for i, (row, x) in enumerate(zip(chunk, cheap(logits))):
                x = x[None, :]
                cond = getattr(row, "condition", "")
                bought = rule.buy(x, row.track_id, routers, cond)
                q = quality(images[i], row.log_roi_area, self.window) if bought else None
                if rule.defer(x, q, row.log_roi_area, row.track_id, routers, bought, cond):
                    take.append(i)
            if take:
                logits15 = self.infer([self.read(chunk[i].frame15, modes[1], bbox=_row_bbox(chunk[i], 15)) for i in take])
                logits[take] = fuse_logits_np(logits[take], logits15, mode=rule.fusion_mode, tau=rule.fusion_tau)
            logits.argmax(1)
        sync(self.device)
        return len(rows) * 1e9 / (perf_counter_ns() - start)


def profile(online, sample_source, cfg, seed):
    rows = list(sample_source.sample(min(len(sample_source), cfg["profile_tracks"]), random_state=seed).itertuples())
    gate_probe = ridge_gate(cfg["ridge_alpha"]).fit(np.eye(3), [0., 1., -1.])
    g0_probe = ridge(cfg["ridge_alpha"]).fit(np.eye(3), [0., 1., -1.])
    g1_probe = ridge_interact(cfg["ridge_alpha"]).fit(np.eye(6), [0., 1., -1., 0., 1., -1.])
    for i in range(cfg["online_warmup"]):
        online.track(rows[i % len(rows)], ("clean", "clean"), forced=(True, True, gate_probe, g1_probe))
    logs = []
    rng = np.random.default_rng(seed)
    for i, row in enumerate(rows):
        schedule = bool(i % 2)
        variants = {
            "base": (False, schedule, None, g0_probe),
            "gate": (False, schedule, gate_probe, g0_probe),
            "quality": (True, schedule, gate_probe, g1_probe),
            "exit": (False, False, None, g0_probe),
            "defer": (False, True, None, g0_probe),
        }
        for label in rng.permutation(list(variants)):
            result = online.track(row, ("clean", "clean"), forced=variants[label])
            logs.append(dict(seed=seed, track_id=row.track_id, variant=label, **result))
    result = pd.DataFrame(logs)
    pivot = result.pivot(index="track_id", columns="variant", values="latency_ms")
    costs = {
        key: max(0.0, float((pivot[b] - pivot[a]).median()))
        for key, a, b in [("gate", "base", "gate"), ("quality", "gate", "quality"), ("defer", "exit", "defer")]
    }
    return result, costs


def calibrate_latency_tolerance(online, dev_cal_offline, modes, conf_rule, routers, cfg, seed, check_time):
    """Repeated online timing of Confidence@10% on dev_cal to lock target latency and tolerance."""
    repeats = max(1, int(cfg.get("cal_timing_repeats", 3)))
    records = list(dev_cal_offline.itertuples())
    if len(records) > 256:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(records), size=256, replace=False)
        records = [records[i] for i in sorted(idx)]
    for i in range(min(cfg["online_warmup"], len(records))):
        r = records[i]
        online.track(TrackPaths(r.track_id, r.frame0, r.frame15, r.log_roi_area, r.condition),
                     modes[r.condition], conf_rule, routers)
    pass_means = []
    rng = np.random.default_rng(seed + 1000)
    for _ in range(repeats):
        latencies = []
        for idx in rng.permutation(len(records)):
            check_time()
            r = records[idx]
            paths = TrackPaths(r.track_id, r.frame0, r.frame15, r.log_roi_area, r.condition)
            res = online.track(paths, modes[r.condition], conf_rule, routers)
            latencies.append(res["latency_ms"])
        pass_means.append(float(np.mean(latencies)))
    mean_ms = float(np.mean(pass_means))
    std_ms = float(np.std(pass_means, ddof=1)) if len(pass_means) > 1 else 0.0
    tol_ms = max(2.0 * std_ms, 0.02 * mean_ms)
    return {
        "cal_conf_mean_ms": mean_ms,
        "cal_conf_std_ms": std_ms,
        "latency_tolerance_ms": float(tol_ms),
        "repeats": repeats,
        "cal_sample_rows": len(records),
    }


def evaluate(online, offline, modes, rules, routers, cfg, seed, check_time):
    rng = np.random.default_rng(seed)
    logs = []
    records = list(offline.itertuples())
    if online.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(online.device)
    for i in range(cfg["online_warmup"]):
        r = records[i % len(records)]
        online.track(r, modes[r.condition], forced=(True, True, None, None))

    replay_cache = {
        rule.name: offline_outcomes(rule, offline, routers, seed)
        for rule in rules
    }
    for i in rng.permutation(len(records)):
        check_time()
        r = records[i]
        for j in rng.permutation(len(rules)):
            rule = rules[j]
            paths = TrackPaths(
                r.track_id,
                r.frame0,
                r.frame15,
                r.log_roi_area,
                r.condition,
                tie_break_key=str(getattr(r, "tie_break_key", "")),
                log_crop_area=float(getattr(r, "log_crop_area", 0.0)),
                f0_bbox=extract_row_bbox(r, 0),
                f15_bbox=extract_row_bbox(r, 15),
            )
            result = online.track(paths, modes[r.condition], rule, routers)
            buy_arr, defer_arr, pred_arr = replay_cache[rule.name]
            buy = bool(buy_arr[i])
            defer = bool(defer_arr[i])
            prediction = int(pred_arr[i])
            expected_read15 = int(defer)
            expected_cnn = 1 if rule.uses_frame15_only() else (1 + int(defer))
            if (
                result["acquire"],
                result["defer"],
                result["prediction"],
                result["n_quality"],
                result["n_read15"],
                result.get("n_cnn_passes", expected_cnn),
            ) != (buy, defer, prediction, int(buy), expected_read15, expected_cnn):
                raise RuntimeError(f"Online/cache mismatch: {seed}/{r.condition}/{r.track_id}/{rule.name}")
            r_d0 = bool(getattr(r, "d0", False))
            r_d1 = bool(getattr(r, "d1", False))
            r_g0 = float(getattr(r, "g0", getattr(r, "score_g0", np.nan)))
            r_g1 = float(getattr(r, "g1", np.nan))
            r_v = float(getattr(r, "v", np.nan))
            g0_correct = bool(r.pf == r.class_id) if r_d0 else bool(r.p0 == r.class_id)
            correct = bool(prediction == r.class_id)
            added_defer = bool((not r_d0) and defer)
            cancelled_defer = bool(r_d0 and (not defer))
            fixed_error = bool((not g0_correct) and correct)
            introduced_error = bool(g0_correct and (not correct))
            row_dict = dict(
                seed=seed,
                condition=r.condition,
                track_id=r.track_id,
                class_id=r.class_id,
                policy=rule.name,
                policy_family=rule.family,
                router=rule.base_router(),
                fusion_mode=rule.fusion_mode,
                fusion_tau=float(rule.fusion_tau),
                max_prob=r.max_prob,
                norm_entropy=r.norm_entropy,
                g0=r_g0,
                g1=r_g1,
                d0=r_d0,
                d1=r_d1,
                v=r_v,
                changed=bool(defer != r_d0),
                added_defer=added_defer,
                cancelled_defer=cancelled_defer,
                fixed_error=fixed_error,
                introduced_error=introduced_error,
                g0_correct=g0_correct,
                correct=correct,
                replay_prediction=prediction,
                **result,
            )
            if hasattr(r, "fold"):
                row_dict["fold"] = int(r.fold)
            if hasattr(r, "lighting_condition"):
                row_dict["lighting_condition"] = str(r.lighting_condition)
            logs.append(row_dict)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(online.device) / (1024 * 1024))
        if online.device.type == "cuda" else 0.0
    )
    out = pd.DataFrame(logs)
    out["peak_vram_mb"] = peak_vram_mb
    return out
