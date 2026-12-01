"""Kaggle notebook and CLI share the same experiment entry point."""
import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
import yaml

from .backbone import cached_frames, make_model, prepare_model
from .benchmark import Online, evaluate, profile
from .data import CONDITIONS, OOD, dataset_root, digest, file_hash, manifest
from .policies import calibrate
from .report import reports, write_table
from .routers import examples, fit

REPO = Path(__file__).resolve().parents[2]


def save_json(path, obj):
    data = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data + "\n")
    os.replace(tmp, path)


class TimeBudget(Exception):
    pass


def run(data, out, config=REPO / "configs/gtsrb.yaml", checkpoints=None, previous=None, device=None):
    started = time.monotonic()
    cfg = yaml.safe_load(Path(config).read_text())
    if not (0 < cfg["report_reserve_hours"] < cfg["hours"] and
            0 <= cfg["acquire_budget"] <= 1 and cfg["cost_per_ms"] >= 0 and
            cfg["profile_tracks"] > 0 and cfg["epochs"] > 0 and cfg["folds"] >= 2 and
            cfg["bootstrap_samples"] > 0 and cfg["image_size"] >= 16 and
            cfg["motion_width"] > 0 and cfg["motion_width"] % 2 == 1 and
            cfg["crop"] == "full_frame" and cfg["fusion"] == "mean_logits" and cfg["seeds"]):
        raise ValueError("Invalid experiment configuration")
    deadline = started + 3600 * (cfg["hours"] - cfg["report_reserve_hours"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = dataset_root(data)
    table = manifest(root, cfg, previous)
    split_sha = digest(table.to_dict("records"))
    inputs = digest([file_hash(root / p) for p in [*table.frame0, *table.frame15]])
    code_sha = digest([file_hash(p) for p in sorted((REPO / "src/voi").glob("*.py"))] +
                      [file_hash(REPO / "third_party/window_early_exit/cascade_utils.py")])
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    runtime = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), gpu=devices,
                   device=str(dev), dtype="float32", python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, cuda=torch.version.cuda)
    external_sha = {}
    if checkpoints:
        for seed in cfg["seeds"]:
            path = Path(checkpoints) / f"seed-{seed}.pt"
            if path.exists():
                external_sha[str(seed)] = file_hash(path)
    identity = digest([cfg, split_sha, inputs, code_sha, runtime, external_sha])
    prov = out / "provenance.json"
    if prov.exists():
        provenance = json.loads(prov.read_text())
        if provenance["identity"] != identity:
            raise ValueError("Results belong to a different protocol/input/runtime. Use a new output directory.")
    else:
        provenance = dict(identity=identity, config_sha=digest(cfg), manifest_sha=split_sha,
                          input_sha=inputs, code_sha=code_sha, git_sha=git.stdout.strip() or None,
                          runtime=runtime, checkpoints={})
        save_json(prov, provenance)
    write_table(table, out / "manifest.csv")
    protocol = dict(config=cfg, conditions=CONDITIONS, ood=OOD, seeds={})
    if (out / "protocol.json").exists():
        protocol = json.loads((out / "protocol.json").read_text())
    save_json(out / "protocol.json", protocol)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    def check_time():
        if time.monotonic() >= deadline:
            raise TimeBudget("Đã đến thời gian dành cho báo cáo.")

    def note(seed, stage, eta=0):
        check_time()
        if stage is None:
            return
        event = dict(seed=seed, stage=stage, elapsed_s=round(time.monotonic() - started, 1),
                     stage_remaining_s=round(eta, 1))
        save_json(out / f"progress-{seed}.json", event)
        print(event, flush=True)
        if eta and time.monotonic() + eta >= deadline:
            raise TimeBudget(f"ETA của seed {seed} vượt ngân sách.")

    def prepare(seed, device):
        folder = out / "cache" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        model, sha, path = prepare_model(root, table, cfg, seed, split_sha, device, folder,
                                       checkpoints, lambda stage, eta: note(seed, stage, eta))
        online = Online(root, model, device, cfg)
        cache = {}
        key = dict(run=identity, config=digest(cfg), split=split_sha, seed=seed, checkpoint=sha,
                   corruption=cfg["corruption_version"])
        def fill(modes):
            for pair in modes.values():
                for frame, mode in zip((0, 15), pair):
                    if (frame, mode) not in cache:
                        note(seed, f"cache F{frame} {mode}")
                        cache[frame, mode] = cached_frames(root, table, model, device, cfg, folder,
                                                           key, frame, mode, check_time)
        fill(CONDITIONS)
        return online, sha, path, fill, cache

    def costs_for(seed, device):
        # Same architecture and preprocessing as the trained model. The timed gate
        # probe uses the same scaler + ridge implementation as the fitted gate.
        folder = out / "cache" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        costs_path = folder / "costs.json"
        if not costs_path.exists():
            online = Online(root, make_model(cfg, False).to(device).eval(), device, cfg)
            profile_log, costs = profile(online, table[table.split.eq("train")], cfg, seed)
            write_table(profile_log, folder / "profile.csv")
            save_json(costs_path, costs)
        write_table(pd.concat([pd.read_csv(p) for p in sorted(out.glob("cache/*/profile.csv"))]),
                    out / "cost_profile.csv")
        return json.loads(costs_path.read_text())

    parts = out / "parts"
    parts.mkdir(exist_ok=True)

    def publish(status):
        logs = sorted(parts.glob("*.parquet"))
        if logs:
            reports(out, pd.concat([pd.read_parquet(p) for p in logs], ignore_index=True), cfg, status)
        else:
            (out / "summary.md").write_text("# VOI-Defer\n\n" + status + "\n")

    def measure(seed, conditions, offline, online, rules, routers, costs):
        for condition in conditions:
            path = parts / f"{seed}-{condition}.parquet"
            if path.exists():
                continue
            note(seed, "online " + condition)
            block = offline[offline.split.eq("eval") & offline.condition.eq(condition)]
            log = evaluate(online, block, conditions, rules, routers, cfg, seed, check_time)
            gate_cost = log.policy.isin(["gate", "mlp"]) * costs["gate"]
            log["cost_ms_est"] = gate_cost + log.acquire * costs["quality"] + log.defer * costs["defer"]
            log["utility"] = log.correct.astype(int) - cfg["cost_per_ms"] * log.cost_ms_est
            write_table(log, path)
            publish("Pilot đang chạy. Bảng gồm những điều kiện đã đo xong.")

    seeds = cfg["seeds"]
    status = "Đã hoàn thành các seed và điều kiện được cấu hình."
    prepared = None
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        for i, seed in enumerate(seeds):
            seed_start = time.monotonic()
            secondary = dev.type == "cuda" and torch.cuda.device_count() >= 2 and i == 1
            assigned = torch.device(f"cuda:{1 - (dev.index or 0)}") if secondary and dev.index in (None, 0, 1) else dev
            if prepared is not None:
                payload = prepared.result()
                prepared = None
            else:
                payload = None
            costs = costs_for(seed, assigned)
            online, sha, path, fill, cache = payload or prepare(seed, assigned)
            provenance["checkpoints"][str(seed)] = dict(sha256=sha, path=str(path), device=str(assigned))
            save_json(prov, provenance)
            examples_id = examples(table, cache, CONDITIONS)
            defer_cost = costs["defer"] * cfg["cost_per_ms"]
            routers = fit(examples_id[examples_id.split.eq("train")], cfg, seed, defer_cost)
            dev_rows = routers.offline(examples_id[examples_id.split.eq("dev")])
            rules, oracle = calibrate(dev_rows, cfg, cfg["cost_per_ms"] * costs["quality"])
            locked = dict(rules=[asdict(r) for r in rules], oracle=oracle, costs_ms=costs,
                          defer_cost=defer_cost)
            if str(seed) in protocol["seeds"] and protocol["seeds"][str(seed)] != locked:
                raise ValueError("Calibration differs from saved protocol")
            protocol["seeds"][str(seed)] = locked
            save_json(out / "protocol.json", protocol)
            measure(seed, CONDITIONS, routers.offline(examples_id[examples_id.split.eq("eval")]),
                    online, rules, routers, costs)
            if oracle["oracle_accuracy_gain_pp"] < 1.0:
                status = f"Pilot dừng mở rộng ở seed {seed}. Oracle trên dev có dư địa dưới 1 điểm %."
                break
            duration = time.monotonic() - seed_start
            next_fits = time.monotonic() + duration * 1.5 < deadline
            if i == 0 and len(seeds) > 1 and dev.type == "cuda" and dev.index in (None, 0, 1) and len(devices) >= 2 and next_fits:
                # Overlap only offline work. Join the other GPU before online timing.
                prepared = pool.submit(prepare, seeds[1], torch.device(f"cuda:{1 - (dev.index or 0)}"))
            if time.monotonic() + duration / 4 >= deadline:
                raise TimeBudget("ETA cho motion blur vượt ngân sách còn lại.")
            fill(OOD)
            if prepared is not None:
                prepared.result()
            ood = examples(table, cache, OOD)
            measure(seed, OOD, routers.offline(ood[ood.split.eq("eval")]), online, rules, routers, costs)
            if cfg["optional_throughput"] and i == len(seeds) - 1 and time.monotonic() + duration / 4 < deadline:
                rows = list(table[table.split.eq("eval")].itertuples())
                rate = online.throughput(rows, CONDITIONS["clean_clean"], rules[-1], routers)
                write_table(pd.DataFrame([dict(seed=seed, batch_size=32, condition="clean_clean",
                                               policy="gate", tracks_per_s=rate)]), out / "throughput.csv")
            if i + 1 < len(seeds) and not next_fits:
                raise TimeBudget("ETA cho seed tiếp theo vượt ngân sách còn lại.")
    except TimeBudget as exc:
        status = "Pilot. " + str(exc)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    publish(status)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="results")
    parser.add_argument("--config", default=REPO / "configs/gtsrb.yaml")
    parser.add_argument("--checkpoints")
    parser.add_argument("--manifest", dest="previous")
    parser.add_argument("--device")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
