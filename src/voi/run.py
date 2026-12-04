"""Kaggle notebook and CLI share the same experiment entry point."""
import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
import yaml

from .backbone import cached_frames, make_model, prepare_model
from .benchmark import Online, calibrate_latency_tolerance, evaluate, profile
from .data import CONDITIONS, OOD, dataset_root, digest, file_hash, manifest
from .fusion import FUSION_MODES, tune_fusion_tau
from .policies import calibrate, calibrate_direction2, fusion_deferral_curve, rq1_sensitivity
from .report import reports, write_table
from .routers import (
    Routers, examples, offline_all_modes, resolve_routers,
    select_hyperparams, select_zero_cost_routers,
)

REPO = Path(__file__).resolve().parents[2]


def save_json(path, obj):
    data = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    os.replace(tmp, path)


class TimeBudget(Exception):
    pass


def run(data, out, config=REPO / "configs/gtsrb.yaml", checkpoints=None, previous=None, device=None):
    started = time.monotonic()
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if not (0 < cfg["report_reserve_hours"] < cfg["hours"] and
            0 <= cfg["acquire_budget"] <= 1 and 0 <= cfg["defer_budget"] <= 1 and
            cfg["cost_per_ms"] >= 0 and cfg["profile_tracks"] > 0 and
            cfg["epochs"] > 0 and cfg["early_stopping_patience"] > 0 and
            cfg["folds"] >= 2 and cfg["bootstrap_samples"] > 0 and
            cfg["image_size"] >= 16 and cfg["local_contrast_window"] >= 3 and
            cfg["motion_width"] > 0 and cfg["motion_width"] % 2 == 1 and
            cfg["crop"] == "full_frame" and cfg["fusion"] == "mean_logits" and
            0 < cfg["dev_fit_fraction"] < 1 and 0 < cfg["dev_cal_fraction"] < 1 and
            0 < cfg["eval_fraction"] < 1 and 0 < cfg["train_val_fraction"] < 1 and
            cfg["seeds"]):
        raise ValueError("Invalid experiment configuration")
    fusion_modes = list(cfg.get("fusion_modes", FUSION_MODES))
    primary_fusion = str(cfg.get("primary_fusion", "entropy_weighted"))
    tau_grid = [float(v) for v in cfg.get("tau_grid", [0.5, 1.0, 2.0, 4.0, 8.0])]
    tau_tune_scope = str(cfg.get("tau_tune_scope", "always_both"))
    early_stop_oracle = bool(cfg.get("early_stop_oracle", False))
    include_legacy_policies = bool(cfg.get("include_legacy_policies", False))
    if not fusion_modes or any(m not in FUSION_MODES for m in fusion_modes):
        raise ValueError("Invalid fusion_modes configuration")
    if primary_fusion not in fusion_modes:
        raise ValueError("primary_fusion must be included in fusion_modes")
    if not tau_grid or any(t <= 0 for t in tau_grid):
        raise ValueError("tau_grid must contain positive temperatures")
    if tau_tune_scope not in ("always_both", "conf_budget"):
        raise ValueError("tau_tune_scope must be always_both or conf_budget")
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
        provenance = json.loads(prov.read_text(encoding="utf-8"))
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
        protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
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

    def prepare(seed, target_device):
        folder = out / "cache" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        model, sha, path, train_stats = prepare_model(
            root, table, cfg, seed, split_sha, target_device, folder,
            checkpoints, lambda stage, eta: note(seed, stage, eta)
        )
        online = Online(root, model, target_device, cfg)
        cache = {}
        key = dict(run=identity, config=digest(cfg), split=split_sha, seed=seed, checkpoint=sha,
                   corruption=cfg["corruption_version"], features="roi-lap-lc-v1")

        def fill(modes):
            for pair in modes.values():
                for frame, mode in zip((0, 15), pair):
                    if (frame, mode) not in cache:
                        note(seed, f"cache F{frame} {mode}")
                        cache[frame, mode] = cached_frames(
                            root, table, model, target_device, cfg, folder,
                            key, frame, mode, check_time
                        )

        fill(CONDITIONS)
        return online, sha, path, fill, cache, train_stats

    def costs_for(seed, target_device):
        # Same architecture and preprocessing as the trained model. The timed probes
        # mirror the scaler + ridge dimensions of gate, g0, and g1.
        folder = out / "cache" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        costs_path = folder / "costs.json"
        if not costs_path.exists():
            sample_src = table[table.split.eq("dev_fit")]
            if len(sample_src) == 0:
                sample_src = table[table.split.eq("train")]
            online = Online(root, make_model(cfg, False).to(target_device).eval(), target_device, cfg)
            profile_log, costs = profile(online, sample_src, cfg, seed)
            write_table(profile_log, folder / "profile.csv")
            save_json(costs_path, costs)
        write_table(pd.concat([pd.read_csv(p) for p in sorted(out.glob("cache/*/profile.csv"))]),
                    out / "cost_profile.csv")
        return json.loads(costs_path.read_text(encoding="utf-8"))

    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    secondary_gpu_s = 0.0

    def latency_cal_for(seed, online, cal_offline, conf_rule, routers):
        folder = out / "cache" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        lat_path = folder / "latency_cal.json"
        lat_key = digest([identity, asdict(conf_rule), int(cfg.get("cal_timing_repeats", 3))])
        if lat_path.exists():
            cached = json.loads(lat_path.read_text(encoding="utf-8"))
            if cached.get("key") != lat_key:
                raise ValueError(f"Incompatible latency calibration cache: {lat_path}")
            return cached["data"]
        data = calibrate_latency_tolerance(
            online, cal_offline, CONDITIONS, conf_rule, routers, cfg, seed, check_time
        )
        save_json(lat_path, {"key": lat_key, "data": data})
        return data

    def publish(status):
        sens_logs = sorted(parts.glob("sensitivity-*.csv"))
        if sens_logs:
            write_table(pd.concat([pd.read_csv(p) for p in sens_logs], ignore_index=True),
                        out / "rq1_sensitivity.csv")
        rq2_curve_logs = sorted(parts.glob("rq2-curve-*.csv"))
        if rq2_curve_logs:
            write_table(pd.concat([pd.read_csv(p) for p in rq2_curve_logs], ignore_index=True),
                        out / "rq2_sensitivity.csv")
        logs = sorted(parts.glob("*.parquet"))
        gpu_hours = ((time.monotonic() - started) + secondary_gpu_s) / 3600.0 if dev.type == "cuda" else 0.0
        if logs:
            reports(out, pd.concat([pd.read_parquet(p) for p in logs], ignore_index=True),
                    cfg, status, protocol=protocol, gpu_hours=gpu_hours)
        else:
            (out / "summary.md").write_text("# VOI-Defer\n\n" + status + "\n", encoding="utf-8")

    def measure(seed, conditions, offline, online, rules, routers, costs):
        primary_r = resolve_routers(routers, primary_fusion)
        for condition in conditions:
            path = parts / f"{seed}-{condition}.parquet"
            if path.exists():
                continue
            note(seed, "online " + condition)
            block = offline[offline.split.eq("eval") & offline.condition.eq(condition)]
            log = evaluate(online, block, conditions, rules, routers, cfg, seed, check_time)
            gate_cost = log.policy.isin(["gate", "gate_no_qcost", "gate_rq2"]) * costs["gate"]
            is_f15 = log["router"].eq("frame15") if "router" in log.columns else log["policy"].eq("frame15")
            extra_defer = log.defer & (~is_f15)
            log["cost_ms_est"] = gate_cost + log.acquire * costs["quality"] + extra_defer * costs["defer"]
            log["utility"] = log.correct.astype(int) - primary_r.lam * log.cost_ms_est
            write_table(log, path)
            publish("Pilot đang chạy. Bảng gồm những điều kiện đã đo xong.")

    def prepare_timed(seed, target_device):
        t0 = time.monotonic()
        res = prepare(seed, target_device)
        return res, time.monotonic() - t0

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
                payload, elapsed_gpu1 = prepared.result()
                secondary_gpu_s += elapsed_gpu1
                prepared = None
            else:
                payload = None
            costs = costs_for(seed, assigned)
            online, sha, path, fill, cache, train_stats = payload or prepare(seed, assigned)
            provenance["checkpoints"][str(seed)] = dict(sha256=sha, path=str(path), device=str(assigned))
            save_json(prov, provenance)

            locked_taus, tau_tuning = tune_fusion_tau(
                table, cache, CONDITIONS, tau_grid,
                defer_budget=cfg["defer_budget"], scope=tau_tune_scope,
            )
            examples_id = examples(
                table, cache, CONDITIONS,
                fusion_modes=fusion_modes, locked_taus=locked_taus, primary_fusion=primary_fusion,
            )
            dev_fit_rows = examples_id[examples_id.split.eq("dev_fit")]
            dev_cal_rows = examples_id[examples_id.split.eq("dev_cal")]

            routers_by_mode = {}
            hp_grid = []
            for mode in fusion_modes:
                r_mode, mode_records = select_zero_cost_routers(
                    dev_fit_rows, dev_cal_rows, cfg, seed, costs, fusion_mode=mode
                )
                routers_by_mode[mode] = r_mode
                hp_grid.extend(mode_records)

            cal_offline = offline_all_modes(dev_cal_rows, routers_by_mode, primary_fusion)
            rules = calibrate_direction2(
                cal_offline, cfg, routers_by_mode, costs, seed,
                fusion_modes, locked_taus, primary_fusion,
            )
            oracle = None
            if include_legacy_policies:
                legacy_routers, legacy_hp = select_hyperparams(dev_fit_rows, dev_cal_rows, cfg, seed, costs)
                legacy_cal = legacy_routers.offline(dev_cal_rows)
                legacy_rules, oracle = calibrate(legacy_cal, cfg, legacy_routers, costs, seed)
                existing_names = {r.name for r in rules}
                for lr in legacy_rules:
                    if lr.name not in existing_names:
                        rules.append(lr)
                legacy_mode = "mean" if "mean" in routers_by_mode else primary_fusion
                routers_by_mode[legacy_mode] = Routers(
                    g0=legacy_routers.g0,
                    g1=legacy_routers.g1,
                    g1_roi=legacy_routers.g1_roi,
                    mlp_u=legacy_routers.mlp_u,
                    gate=legacy_routers.gate,
                    defer_cost=legacy_routers.defer_cost,
                    lam=legacy_routers.lam,
                    alpha=legacy_routers.alpha,
                )
                cal_offline = offline_all_modes(dev_cal_rows, routers_by_mode, primary_fusion)
                hp_grid.extend(legacy_hp)

            conf_rule = next(
                (r for r in rules if r.name == "confidence__mean"),
                next(r for r in rules if r.base_router() == "confidence"),
            )
            latency_cal = latency_cal_for(seed, online, cal_offline, conf_rule, routers_by_mode)
            primary_r = routers_by_mode[primary_fusion]
            alpha_by_mode = {
                mode: {
                    "seed": int(seed),
                    "fusion_mode": mode,
                    "alpha_g0": getattr(r_m, "alpha_g0", r_m.alpha),
                    "alpha_g1_roi": getattr(r_m, "alpha_g1_roi", r_m.alpha),
                }
                for mode, r_m in routers_by_mode.items()
            }
            locked = dict(
                rules=[asdict(r) for r in rules],
                oracle=oracle,
                costs_ms=costs,
                defer_cost=primary_r.defer_cost,
                lam=primary_r.lam,
                alpha=primary_r.alpha,
                alpha_g0=getattr(primary_r, "alpha_g0", primary_r.alpha),
                alpha_g1_roi=getattr(primary_r, "alpha_g1_roi", primary_r.alpha),
                alpha_by_mode=alpha_by_mode,
                hp_grid=hp_grid,
                locked_taus=locked_taus,
                tau_tuning=tau_tuning,
                primary_fusion=primary_fusion,
                fusion_modes=fusion_modes,
                latency_cal=latency_cal,
                train_stats=train_stats,
            )
            if str(seed) in protocol["seeds"] and protocol["seeds"][str(seed)] != locked:
                raise ValueError("Calibration differs from saved protocol")
            protocol["seeds"][str(seed)] = locked
            save_json(out / "protocol.json", protocol)

            eval_id = offline_all_modes(examples_id[examples_id.split.eq("eval")], routers_by_mode, primary_fusion)
            if include_legacy_policies:
                legacy_mode = "mean" if "mean" in routers_by_mode else primary_fusion
                sens_df = rq1_sensitivity(cal_offline, eval_id, cfg, routers_by_mode[legacy_mode], costs, seed)
                write_table(sens_df, parts / f"sensitivity-{seed}.csv")

            measure(seed, CONDITIONS, eval_id, online, rules, routers_by_mode, costs)
            if early_stop_oracle and oracle is not None and oracle["oracle_accuracy_gain_pp"] < 1.0:
                status = f"Pilot dừng mở rộng ở seed {seed}. Oracle trên dev_cal có dư địa dưới 1 điểm %."
                break
            duration = time.monotonic() - seed_start
            next_fits = time.monotonic() + duration * 1.5 < deadline
            if i == 0 and len(seeds) > 1 and dev.type == "cuda" and dev.index in (None, 0, 1) and len(devices) >= 2 and next_fits:
                # Overlap only offline work. Join the other GPU before online timing.
                prepared = pool.submit(prepare_timed, seeds[1], torch.device(f"cuda:{1 - (dev.index or 0)}"))
            if time.monotonic() + duration / 4 >= deadline:
                raise TimeBudget("ETA cho motion blur vượt ngân sách còn lại.")
            fill(OOD)
            if prepared is not None:
                # Ensure secondary GPU finishes before online timing without consuming payload yet.
                wait([prepared])
            ood = examples(
                table, cache, OOD,
                fusion_modes=fusion_modes, locked_taus=locked_taus, primary_fusion=primary_fusion,
            )
            eval_ood = offline_all_modes(ood[ood.split.eq("eval")], routers_by_mode, primary_fusion)
            measure(seed, OOD, eval_ood, online, rules, routers_by_mode, costs)

            rq2_curve_df = fusion_deferral_curve(
                cal_offline,
                pd.concat([eval_id, eval_ood], ignore_index=True),
                cfg,
                routers_by_mode,
                costs,
                seed,
                fusion_modes,
                locked_taus,
            )
            write_table(rq2_curve_df, parts / f"rq2-curve-{seed}.csv")

            if cfg["optional_throughput"] and i == len(seeds) - 1 and time.monotonic() + duration / 4 < deadline:
                rows = list(table[table.split.eq("eval")].itertuples())
                target_rule = next((r for r in rules if r.name == f"confidence__{primary_fusion}"), rules[0])
                rate = online.throughput(rows, CONDITIONS["clean_clean"], target_rule, routers_by_mode)
                write_table(pd.DataFrame([dict(seed=seed, batch_size=32, condition="clean_clean",
                                               policy=target_rule.name, tracks_per_s=rate)]), out / "throughput.csv")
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
    parser.add_argument("--mode", choices=["legacy", "proposal"], default="legacy")
    parser.add_argument("--dataset", choices=["gtsrb", "lisa_sign", "lisa_light"], default=None)
    parser.add_argument("--run-mode", choices=["smoke_test", "full"], default="smoke_test")
    parser.add_argument("--smoke-data-mode", choices=["synthetic", "dataset"], default="synthetic")
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoints")
    parser.add_argument("--manifest", dest="previous")
    parser.add_argument("--old-results", dest="old_results")
    parser.add_argument("--pilot-manifest", dest="pilot_manifest")
    parser.add_argument("--pilot-ids-sha", dest="pilot_ids_sha")
    parser.add_argument("--allow-unverified-pilot", action="store_true")
    parser.add_argument("--reconstruct-pilot-from-legacy-seed", action="store_true")
    parser.add_argument("--train-seeds", default=None, help="Comma-separated training seeds, e.g. 17,29,42,53,71")
    parser.add_argument("--locked-manifest", dest="locked_manifest", default=None)
    parser.add_argument("--seed17-results", dest="seed17_results", default=None)
    parser.add_argument("--enforce-seed17-regression", action="store_true", default=None)
    parser.add_argument("--device")
    args = parser.parse_args()
    cfg_path = Path(args.config) if args.config else (REPO / f"configs/{args.dataset or 'gtsrb'}.yaml")
    if args.mode == "proposal":
        from .proposal_pipeline import run_proposal_all

        parsed_seeds = (
            [int(tok.strip()) for tok in args.train_seeds.split(",") if tok.strip()]
            if args.train_seeds else None
        )
        run_proposal_all(
            data_path=args.data,
            out_dir=args.out,
            config_path=cfg_path,
            run_mode=args.run_mode,
            smoke_data_mode=args.smoke_data_mode,
            old_results_dir=args.old_results,
            pilot_manifest_path=args.pilot_manifest or args.previous,
            pilot_ids_sha=args.pilot_ids_sha,
            allow_unverified_pilot=args.allow_unverified_pilot,
            reconstruct_pilot_from_legacy_seed=args.reconstruct_pilot_from_legacy_seed,
            device_str=args.device,
            train_seeds=parsed_seeds,
            locked_manifest_path=args.locked_manifest,
            reuse_seed17_dir=args.seed17_results,
            enforce_seed17_regression=args.enforce_seed17_regression,
        )
        return
    if not args.data:
        parser.error("--data is required in legacy mode")
    run(
        data=args.data,
        out=args.out or "results",
        config=cfg_path,
        checkpoints=args.checkpoints,
        previous=args.previous,
        device=args.device,
    )


if __name__ == "__main__":
    main()
