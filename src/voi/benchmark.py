from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from .backbone import sync, transform
from .data import quality, read_image
from .routers import CHEAP, cheap, ridge


@dataclass(frozen=True)
class TrackPaths:
    track_id: str
    frame0: str
    frame15: str


class Online:
    def __init__(self, root, model, device, cfg):
        self.root, self.model, self.device, self.cfg = root, model, device, cfg
        self.convert = transform(cfg)

    def read(self, name, mode):
        return read_image(self.root / name, mode, self.cfg)

    def infer(self, images):
        x = torch.stack([self.convert(im) for im in images]).to(self.device)
        return self.model(x).cpu().numpy()

    @torch.inference_mode()
    def track(self, row, modes, rule=None, routers=None, forced=None):
        sync(self.device)
        start = perf_counter_ns()
        img = self.read(row.frame0, modes[0])
        logits = self.infer([img])[0]
        x = cheap(logits)
        n_quality = n_read15 = 0
        if forced is None:
            buy = rule.buy(x, row.track_id, routers)
        else:
            buy, defer, probe = forced
            if probe is not None:
                probe.predict(x)
        if buy:
            q = quality(img)
            n_quality += 1
        if forced is None:
            g = routers.g1.predict(np.column_stack((x, q[None, :])))[0] if buy else routers.g0.predict(x)[0]
            defer = bool(g > routers.defer_cost)
        if defer:
            second = self.read(row.frame15, modes[1])
            n_read15 += 1
            logits = logits + self.infer([second])[0]
        pred = int(logits.argmax())
        sync(self.device)
        return {"prediction": pred, "acquire": bool(buy), "defer": bool(defer),
                "n_quality": n_quality, "n_read15": n_read15,
                "latency_ms": (perf_counter_ns() - start) / 1e6}

    @torch.inference_mode()
    def throughput(self, rows, modes, rule, routers):
        # Chronometer includes loading, host/device transfer and partial final batch.
        sync(self.device)
        start = perf_counter_ns()
        for k in range(0, len(rows), 32):
            chunk = rows[k:k + 32]
            images = [self.read(r.frame0, modes[0]) for r in chunk]
            logits = self.infer(images)
            take = []
            for i, (row, x) in enumerate(zip(chunk, cheap(logits))):
                x = x[None, :]
                if rule.buy(x, row.track_id, routers):
                    features = np.column_stack((x, quality(images[i])[None, :]))
                    value = routers.g1.predict(features)[0]
                else:
                    value = routers.g0.predict(x)[0]
                if value > routers.defer_cost:
                    take.append(i)
            if take:
                logits[take] += self.infer([self.read(chunk[i].frame15, modes[1]) for i in take])
            logits.argmax(1)
        sync(self.device)
        return len(rows) * 1e9 / (perf_counter_ns() - start)


def profile(online, train, cfg, seed):
    rows = list(train.sample(min(len(train), cfg["profile_tracks"]), random_state=seed).itertuples())
    probe = ridge(cfg["ridge_alpha"]).fit(np.eye(3), [0., 1., -1.])
    for i in range(cfg["online_warmup"]):
        online.track(rows[i % len(rows)], ("clean", "clean"), forced=(True, True, probe))
    logs = []
    rng = np.random.default_rng(seed)
    for i, row in enumerate(rows):
        schedule = bool(i % 2)
        variants = {"base": (False, schedule, None), "gate": (False, schedule, probe),
                    "quality": (True, schedule, probe), "exit": (False, False, None),
                    "defer": (False, True, None)}
        for label in rng.permutation(list(variants)):
            result = online.track(row, ("clean", "clean"), forced=variants[label])
            logs.append(dict(seed=seed, track_id=row.track_id, variant=label, **result))
    result = pd.DataFrame(logs)
    pivot = result.pivot(index="track_id", columns="variant", values="latency_ms")
    costs = {key: max(0., float((pivot[b] - pivot[a]).median())) for key, a, b in
             [("gate", "base", "gate"), ("quality", "gate", "quality"), ("defer", "exit", "defer")]}
    return result, costs


def evaluate(online, offline, modes, rules, routers, cfg, seed, check_time):
    rng = np.random.default_rng(seed)
    logs = []
    records = list(offline.itertuples())
    for i in range(cfg["online_warmup"]):
        r = records[i % len(records)]
        online.track(r, modes[r.condition], forced=(True, True, None))
    for i in rng.permutation(len(records)):
        check_time()
        r = records[i]
        x = np.array([[getattr(r, col) for col in CHEAP]])
        for j in rng.permutation(len(rules)):
            rule = rules[j]
            paths = TrackPaths(r.track_id, r.frame0, r.frame15)
            result = online.track(paths, modes[r.condition], rule, routers)
            # Audit after the clock stops; online.track never sees cached logits/labels.
            buy = rule.buy(x, r.track_id, routers)
            defer = bool(r.d1 if buy else r.d0)
            prediction = r.pf if defer else r.p0
            if (result["acquire"], result["defer"], result["prediction"], result["n_quality"],
                result["n_read15"]) != (buy, defer, prediction, int(buy), int(defer)):
                raise RuntimeError(f"Online/cache mismatch: {seed}/{r.condition}/{r.track_id}/{rule.name}")
            logs.append(dict(seed=seed, condition=r.condition, track_id=r.track_id, class_id=r.class_id,
                             policy=rule.name, u=r.u, g0=r.g0, g1=r.g1, v=r.v,
                             changed=defer != r.d0, correct=prediction == r.class_id,
                             replay_prediction=prediction, **result))
    return pd.DataFrame(logs)
