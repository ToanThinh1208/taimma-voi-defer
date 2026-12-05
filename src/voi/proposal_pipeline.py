"""Shared 6-stage proposal pipeline for TAIMMA GTSRB (notebook + CLI + fold workers)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

from .backbone import (
    cached_fold_frames,
    fold_checkpoint_meta,
    make_model,
    prepare_fold_model,
)
from .benchmark import Online, evaluate
from .benchmark_pipeline import runtime_metadata, save_json
from .data import (
    COLUMNS,
    ROI_SOURCE_GT,
    _build_inventory_outputs,
    anonymous_tie_key,
    build_proposal_manifest,
    compare_pilot_ids_with_legacy_seed,
    dataset_root,
    digest,
    file_hash,
    identify_pilot_tracks,
    inventory_tracks,
    load_and_verify_locked_proposal_manifest,
    manifest as legacy_manifest,
    read_manifest_csv,
    roi_crop_correlation,
    scan_tracks_pre_dedup,
)
from .fixed_budget import (
    _clean_int_or_float,
    budget_k,
    build_budget_sensitivity_contrasts,
    build_multiseed_contrasts,
    build_router_pair_overlap_table,
    build_rq1_fold_contrasts,
    compare_router_pair_fixed_budget,
    evaluate_day_to_night_transfer,
    evaluate_lighting_subgroups,
    evaluate_multiseed_fixed_budget,
    evaluate_proposal_fixed_budget,
    evaluate_roi_size_stratification,
    evaluate_rq2_by_lighting,
    evaluate_rq2_dual_oracle,
    format_table5_overlap_display,
    select_topk_mask,
    verify_proposal_invariants,
)
from .lisa import (
    create_synthetic_lisa_light_dataset,
    create_synthetic_lisa_sign_dataset,
    dataset_data_sha,
    resolve_dataset_root,
    scan_lisa_light_tracks_pre_dedup,
    scan_lisa_sign_tracks_pre_dedup,
)
from .policies import Rule, build_proposal_online_rules, offline_outcomes
from .report import (
    build_early_exit_tradeoff_curve,
    build_proposal_table1_data_split,
    build_proposal_table2_clean_accuracy,
    build_rq3_horizon_tradeoff_table,
    compute_paired_disagreement_power,
    paired_lighting_bootstrap,
    paired_multiseed_oof_bootstrap,
    paired_oof_bootstrap,
    paired_rq2_oracle_bootstrap,
    plot_early_exit_tradeoff_curve,
    plot_lighting_day_vs_night,
    plot_proposal_figure1_dual_oracle,
    plot_proposal_figure2_timely_accuracy,
    plot_proposal_figure_seed_stability,
    summarize_rq3_by_lighting,
    summarize_rq3_online,
    write_proposal_summary,
    write_table,
)
from .routers import (
    PROPOSAL_ALL_ROUTERS,
    PROPOSAL_CORE_ROUTERS,
    PROPOSAL_DISPLAY_LABELS,
    PROPOSAL_INTERACTION_ROUTERS,
    ProposalRouterBundle,
    compute_fusion_targets,
    extract_frame0_features,
    fit_proposal_routers,
)

REPO = Path(__file__).resolve().parents[2]
HISTORICAL_COMMIT_SHA = "054b63227295ec4118e7765836a35896b1d74fea"


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def make_proposal_config(
    run_mode: str,
    base_config_path=REPO / "configs/gtsrb.yaml",
    smoke_data_mode: str = "synthetic",
    allow_unverified_pilot: bool = False,
    reconstruct_pilot_from_legacy_seed: bool = False,
    train_seeds: list[int] | None = None,
) -> dict:
    """Build locked configuration for proposal execution in smoke_test or full mode."""
    if run_mode not in {"smoke_test", "full"}:
        raise ValueError(f"run_mode must be 'smoke_test' or 'full', got {run_mode!r}")
    if smoke_data_mode not in {"synthetic", "dataset"}:
        raise ValueError(f"smoke_data_mode must be 'synthetic' or 'dataset', got {smoke_data_mode!r}")

    raw = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(raw)
    p = copy.deepcopy(cfg.get("proposal", {}))
    dataset = str(cfg.get("dataset", p.get("dataset", "gtsrb"))).lower()
    display_defaults = {
        "gtsrb": "GTSRB",
        "lisa_sign": "LISA Traffic Sign",
        "lisa_light": "LISA Traffic Light",
    }
    p.setdefault("dataset", dataset)
    p.setdefault("dataset_display_name", display_defaults.get(dataset, dataset))
    p.setdefault("require_pilot_exclusion", dataset == "gtsrb")
    p.setdefault("repo_url", "https://github.com/ToanThinh1208/taimma-voi-defer")
    p.setdefault("historical_commit_sha", HISTORICAL_COMMIT_SHA)
    p.setdefault("baseline_git_sha", "e357f23906ac1623b1a6ab7634814ee2534a0747")
    p.setdefault("outer_folds", 3)
    p.setdefault("split_seed", int(p.get("primary_seed", cfg.get("split_seed", 17))))
    p.setdefault("primary_seed", 17)
    p.setdefault("train_seeds", [17, 29, 42, 53, 71])
    p.setdefault("train_seeds_smoke", [17, 29])
    p.setdefault("tie_break_seed", 202604)
    p.setdefault("bootstrap_seed", int(p.get("primary_seed", 17)))
    p.setdefault("rq3_online_seeds", [int(p.get("primary_seed", 17))])
    p.setdefault("inner_backbone_fraction", 0.70)
    p.setdefault("inner_dev_fit_fraction", 0.15)
    p.setdefault("inner_dev_cal_fraction", 0.15)
    p.setdefault("train_val_fraction", 0.15)
    p.setdefault("expected_pilot_count", 261 if dataset == "gtsrb" else 0)
    p.setdefault("primary_fusion", "mean")
    p.setdefault("defer_budget", 0.10)
    p.setdefault("clean_sensitivity_budgets", [0.05, 0.10, 0.25])
    p.setdefault("early_exit_curve_budgets", [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0])
    p.setdefault("alpha_grid", [0.1, 1.0, 10.0, 100.0])
    p.setdefault("alpha_tie_rule", "smallest_alpha")
    p.setdefault("bootstrap_samples_full", 10000)
    p.setdefault("bootstrap_samples_smoke", 100)
    p.setdefault("practical_margin_pp", 1.0)
    p.setdefault("power_target_pp", 1.0)
    p.setdefault("power_sim_draws_full", 5000)
    p.setdefault("power_sim_draws_smoke", 400)
    p.setdefault("dev_conditions", {"clean_clean": ["clean", "clean"]})
    p.setdefault("eval_conditions_full", {
        "clean_clean": ["clean", "clean"],
        "blur_clean": ["gaussian", "clean"],
        "clean_blur": ["clean", "gaussian"],
        "blur_blur": ["gaussian", "gaussian"],
        "motion_clean": ["motion", "clean"],
        "clean_motion": ["clean", "motion"],
    })
    p.setdefault("eval_conditions_smoke", {
        "clean_clean": ["clean", "clean"],
        "clean_blur": ["clean", "gaussian"],
    })
    p.setdefault("rq2_pairs", [["clean_clean", "clean_blur"], ["blur_clean", "blur_blur"]])
    p.setdefault("rq1_shift_routers", ["confidence", "margin", "g0", "g1_roi"])
    p.setdefault("rq3_online_routers", ["confidence", "margin", "g0", "g1_roi"])
    p.setdefault("budget_hours", 10.0)

    primary_seed = int(p["primary_seed"])
    if train_seeds is not None:
        raw_seeds = [int(s) for s in train_seeds]
    elif run_mode == "smoke_test":
        raw_seeds = [int(s) for s in p["train_seeds_smoke"]]
    else:
        raw_seeds = [int(s) for s in p["train_seeds"]]
    active_seeds = list(dict.fromkeys(raw_seeds))
    if not active_seeds:
        active_seeds = [primary_seed]
    if primary_seed in active_seeds and active_seeds[0] != primary_seed:
        active_seeds = [primary_seed, *[s for s in active_seeds if s != primary_seed]]

    p["run_mode"] = run_mode
    p["smoke_data_mode"] = smoke_data_mode
    p["allow_unverified_pilot"] = bool(allow_unverified_pilot)
    p["reconstruct_pilot_from_legacy_seed"] = bool(reconstruct_pilot_from_legacy_seed)
    p["active_train_seeds"] = active_seeds
    p["bootstrap_samples"] = int(p["bootstrap_samples_smoke"] if run_mode == "smoke_test" else p["bootstrap_samples_full"])
    p["power_sim_draws"] = int(p["power_sim_draws_smoke"] if run_mode == "smoke_test" else p["power_sim_draws_full"])
    p["eval_conditions"] = dict(p["eval_conditions_smoke"] if run_mode == "smoke_test" else p["eval_conditions_full"])

    cfg["proposal"] = p
    cfg["dataset"] = dataset
    cfg["num_classes"] = int(cfg.get("num_classes", 43))
    cfg["run_mode"] = run_mode
    cfg["primary_fusion"] = str(p["primary_fusion"])
    cfg["fusion"] = "mean_logits"
    cfg["defer_budget"] = float(p["defer_budget"])
    cfg["alpha_grid"] = [float(a) for a in p["alpha_grid"]]
    cfg["seeds"] = active_seeds
    cfg["split_seed"] = int(p["split_seed"])
    cfg["bootstrap_samples"] = int(p["bootstrap_samples"])
    if run_mode == "smoke_test":
        cfg["epochs"] = min(int(cfg.get("epochs", 100)), 2)
        cfg["early_stopping_patience"] = min(int(cfg.get("early_stopping_patience", 8)), 1)
        cfg["imagenet"] = False
        cfg["amp"] = False
        cfg["online_warmup"] = 1
    return cfg


def create_synthetic_proposal_dataset(
    dest_dir: Path,
    n_classes: int = 6,
    tracks_per_class: int = 16,
    seed: int = 17,
) -> dict:
    """Create a synthetic GTSRB-format dataset with intentional edge cases and a historical pilot manifest."""
    dest_dir = Path(dest_dir)
    if (dest_dir / "Train.csv").is_file() and (dest_dir / "pilot_manifest.csv").is_file():
        return {
            "data_root": dest_dir,
            "pilot_manifest_path": dest_dir / "pilot_manifest.csv",
            "reused": True,
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    rows = []

    for cls in range(int(n_classes)):
        (dest_dir / f"Train/{cls}").mkdir(parents=True, exist_ok=True)
        for trk in range(int(tracks_per_class)):
            w = int(20 + ((cls * 7 + trk * 3) % 24))
            h = int(20 + ((cls * 5 + trk * 5) % 24))
            roi_w = max(8, w - 4)
            roi_h = max(8, h - 4)
            base_val = int(25 + (cls * 35) % 200)
            for frame in (0, 15):
                name = f"Train/{cls}/{cls:05d}_{trk:05d}_{frame:05d}.png"
                pixels = np.full((h, w, 3), base_val, dtype=np.uint8)
                pixels[:, w // 2, :] = (base_val + (40 if frame == 0 else 120)) % 256
                pixels[1:5, 1:5, :] = rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8)
                pixels[-3:, -3:, 0] = (cls * 41 + trk * 13 + frame) % 256
                Image.fromarray(pixels).save(dest_dir / name)
                rows.append((cls, name, 2, 2, 2 + roi_w, 2 + roi_h))

    # Intentional inventory edge cases (must be recorded without aborting):
    # 1. Missing Frame-15 image file.
    name_miss0 = "Train/0/00000_00990_00000.png"
    Image.new("RGB", (24, 24), (10, 20, 30)).save(dest_dir / name_miss0)
    rows.append((0, name_miss0, 2, 2, 20, 20))
    rows.append((0, "Train/0/00000_00990_00015.png", 2, 2, 20, 20))

    # 2. Invalid ROI box (x2 <= x1).
    for frame in (0, 15):
        nm = f"Train/0/00000_00991_{frame:05d}.png"
        Image.new("RGB", (24, 24), (50 + frame, 60, 70)).save(dest_dir / nm)
        rows.append((0, nm, 5, 5, 5, 18))

    # 3. Duplicate pixel content copy of track (0, 0).
    for frame in (0, 15):
        src_nm = f"Train/0/00000_00000_{frame:05d}.png"
        dup_nm = f"Train/0/00000_00992_{frame:05d}.png"
        with Image.open(dest_dir / src_nm) as im:
            im.save(dest_dir / dup_nm)
        rows.append((0, dup_nm, 2, 2, 18, 18))

    df = pd.DataFrame(rows, columns=["ClassId", "Path", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"])
    df.to_csv(dest_dir / "Train.csv", index=False)

    # Create a clean historical pilot manifest (first 2 tracks of each class marked split=eval,
    # plus dev_fit/dev_cal/train for pilot replay smoke testing).
    valid_df, _, _, _ = inventory_tracks(dest_dir)
    pilot_rows = []
    for cls_id, grp in valid_df.groupby("class_id", sort=True):
        grp = grp.sort_values("track_id").reset_index(drop=True)
        for idx, r in enumerate(grp.itertuples(index=False)):
            if idx < 2:
                sp = "eval"
            elif idx < 4:
                sp = "dev_fit"
            elif idx < 6:
                sp = "dev_cal"
            else:
                sp = "train"
            pilot_rows.append({
                "class_id": int(cls_id),
                "track_id": str(r.track_id),
                "frame0": str(r.frame0),
                "frame15": str(r.frame15),
                "log_roi_area": float(r.log_roi_area),
                "split": sp,
            })
    pilot_df = pd.DataFrame(pilot_rows)
    pilot_path = dest_dir / "pilot_manifest.csv"
    pilot_df.to_csv(pilot_path, index=False)
    return {
        "data_root": dest_dir,
        "pilot_manifest_path": pilot_path,
        "reused": False,
    }


def _required_frame_mode_pairs(cond_map: dict) -> list[tuple[int, str]]:
    pairs = set()
    for m0, m15 in cond_map.values():
        pairs.add((0, str(m0)))
        pairs.add((15, str(m15)))
    return sorted(pairs)


def _eval_rules_offline_like_online(df: pd.DataFrame, rules: list[Rule], bundle: ProposalRouterBundle) -> pd.DataFrame:
    """Compute exact offline decisions for calibrated online rules and check tie consistency."""
    rows = []
    for rule in rules:
        _, defer, pred = offline_outcomes(rule, df, bundle, seed=bundle.seed)
        rows.append((rule.name, defer, pred))
    return rows


def stage0_setup_and_provenance(
    run_mode: str = "smoke_test",
    data_path=None,
    out_dir=None,
    config_path=REPO / "configs/gtsrb.yaml",
    smoke_data_mode: str = "synthetic",
    old_results_dir=None,
    pilot_manifest_path=None,
    pilot_ids_sha: str | None = None,
    allow_unverified_pilot: bool = False,
    reconstruct_pilot_from_legacy_seed: bool = False,
    device_str: str | None = None,
    train_seeds: list[int] | None = None,
    locked_manifest_path=None,
    reuse_seed17_dir=None,
    enforce_seed17_regression: bool | None = None,
) -> dict:
    """Stage 0: resolve config, data root, output dir, SHA provenance, and determinism."""
    cfg = make_proposal_config(
        run_mode=run_mode,
        base_config_path=config_path,
        smoke_data_mode=smoke_data_mode,
        allow_unverified_pilot=allow_unverified_pilot,
        reconstruct_pilot_from_legacy_seed=reconstruct_pilot_from_legacy_seed,
        train_seeds=train_seeds,
    )
    if out_dir is None:
        default_name = "results_proposal" if run_mode == "full" else "results_proposal_smoke"
        out_path = Path(default_name).resolve()
    else:
        out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_pilot_manifest = Path(pilot_manifest_path).resolve() if pilot_manifest_path else None
    resolved_old_results = Path(old_results_dir).resolve() if old_results_dir else None
    if resolved_pilot_manifest is None and resolved_old_results is not None:
        cand = resolved_old_results / "manifest.csv"
        if cand.is_file():
            resolved_pilot_manifest = cand

    resolved_reuse_seed17 = Path(reuse_seed17_dir).resolve() if reuse_seed17_dir else None
    resolved_locked_manifest = Path(locked_manifest_path).resolve() if locked_manifest_path else None
    if resolved_locked_manifest is None and resolved_reuse_seed17 is not None:
        cand_lock_man = resolved_reuse_seed17 / "manifest.csv"
        if cand_lock_man.is_file():
            resolved_locked_manifest = cand_lock_man

    dataset = str(cfg.get("dataset", "gtsrb")).lower()
    if run_mode == "smoke_test" and smoke_data_mode == "synthetic" and data_path is None:
        if dataset == "lisa_sign":
            synth_info = create_synthetic_lisa_sign_dataset(out_path / "synthetic_data", seed=int(cfg["proposal"]["split_seed"]))
            data_root = synth_info["data_root"]
        elif dataset == "lisa_light":
            synth_info = create_synthetic_lisa_light_dataset(out_path / "synthetic_data", seed=int(cfg["proposal"]["split_seed"]))
            data_root = synth_info["data_root"]
        else:
            synth_info = create_synthetic_proposal_dataset(out_path / "synthetic_data", seed=int(cfg["proposal"]["split_seed"]))
            data_root = synth_info["data_root"]
            if resolved_pilot_manifest is None:
                resolved_pilot_manifest = synth_info["pilot_manifest_path"]
    else:
        if data_path is None:
            raise ValueError("data_path is required when smoke_data_mode='dataset' or run_mode='full'")
        data_root = resolve_dataset_root(data_path, dataset=dataset, cfg=cfg)

    device = torch.device(device_str or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    git_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    current_git_sha = git_proc.stdout.strip() or "unknown"
    code_files = sorted((REPO / "src/voi").glob("*.py")) + [
        REPO / "third_party/window_early_exit/cascade_utils.py",
        Path(config_path),
    ]
    code_sha = digest([file_hash(p) for p in code_files if Path(p).is_file()])
    config_sha = digest(cfg)
    data_sha = dataset_data_sha(data_root, dataset=dataset, cfg=cfg)

    repo_url = str(cfg["proposal"].get("repo_url", "https://github.com/ToanThinh1208/taimma-voi-defer")).rstrip("/")
    commit_url = f"{repo_url}/tree/{current_git_sha}" if current_git_sha != "unknown" else repo_url
    enforce_reg = (
        bool(enforce_seed17_regression)
        if enforce_seed17_regression is not None
        else bool(
            dataset == "gtsrb"
            and run_mode == "full"
            and (resolved_locked_manifest is not None or resolved_reuse_seed17 is not None)
        )
    )

    provenance = {
        "dataset": dataset,
        "repo_url": repo_url,
        "commit_url": commit_url,
        "historical_commit_sha": str(cfg["proposal"]["historical_commit_sha"]),
        "baseline_git_sha": str(cfg["proposal"]["baseline_git_sha"]),
        "current_git_sha": current_git_sha,
        "code_sha": code_sha,
        "config_sha": config_sha,
        "data_sha": data_sha,
        "run_mode": run_mode,
        "smoke_data_mode": smoke_data_mode,
        "split_seed": int(cfg["proposal"]["split_seed"]),
        "primary_seed": int(cfg["proposal"]["primary_seed"]),
        "train_seeds": [int(s) for s in cfg["proposal"]["active_train_seeds"]],
        "tie_break_seed": int(cfg["proposal"]["tie_break_seed"]),
        "bootstrap_seed": int(cfg["proposal"]["bootstrap_seed"]),
        "data_root": str(data_root),
        "out_dir": str(out_path),
        "old_results_dir": str(resolved_old_results) if resolved_old_results else None,
        "pilot_manifest_path": str(resolved_pilot_manifest) if resolved_pilot_manifest else None,
        "pilot_ids_sha_expected": pilot_ids_sha,
        "locked_manifest_path": str(resolved_locked_manifest) if resolved_locked_manifest else None,
        "reuse_seed17_dir": str(resolved_reuse_seed17) if resolved_reuse_seed17 else None,
        "enforce_seed17_regression": enforce_reg,
        "runtime": runtime_metadata(device),
    }
    save_json(out_path / "locked_config.json", _to_builtin(cfg))
    save_json(out_path / "provenance.json", _to_builtin(provenance))

    return {
        "cfg": cfg,
        "data_root": data_root,
        "out_dir": out_path,
        "device": device,
        "old_results_dir": resolved_old_results,
        "pilot_manifest_path": resolved_pilot_manifest,
        "pilot_ids_sha": pilot_ids_sha,
        "locked_manifest_path": resolved_locked_manifest,
        "reuse_seed17_dir": resolved_reuse_seed17,
        "enforce_seed17_regression": enforce_reg,
        "provenance": provenance,
        "code_sha": code_sha,
        "config_sha": config_sha,
        "data_sha": data_sha,
        "started_monotonic": time.monotonic(),
    }


def _clean_env_path(name: str) -> str | None:
    val = (os.environ.get(name, "") or "").strip()
    if not val or ("<" in val and ">" in val):
        return None
    return val


def _parse_seed_list_env(raw_val: str | None) -> list[int] | None:
    if not raw_val or not raw_val.strip():
        return None
    return [int(tok.strip()) for tok in raw_val.split(",") if tok.strip()]


DEFAULT_KAGGLE_DATASETS = {
    "gtsrb": "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign",
    "lisa_sign": "omkarnadkarni/lisa-traffic-sign",
    "lisa_light": "mbornoe/lisa-traffic-light-dataset",
}


def _is_kaggle_batch() -> bool:
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "batch"


def download_kaggle_dataset(slug: str) -> str:
    """Download a public Kaggle dataset via kagglehub, safely falling back to HTTP in batch sessions."""
    try:
        import kagglehub  # type: ignore
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
        import kagglehub  # type: ignore

    if not _is_kaggle_batch():
        try:
            return str(kagglehub.dataset_download(slug))
        except Exception as first_exc:
            in_proc_err = first_exc
    else:
        in_proc_err = None

    # Fallback 1: force HTTP resolver in-process (bypasses DatasetKaggleCacheResolver attach API).
    prev_disable = os.environ.get("DISABLE_KAGGLE_CACHE")
    os.environ["DISABLE_KAGGLE_CACHE"] = "1"
    try:
        return str(kagglehub.dataset_download(slug))
    except Exception as exc1:
        fallback1_err = exc1
    finally:
        if prev_disable is None:
            os.environ.pop("DISABLE_KAGGLE_CACHE", None)
        else:
            os.environ["DISABLE_KAGGLE_CACHE"] = prev_disable

    # Fallback 2: clean subprocess HTTP download without Kaggle kernel attach/proxy env vars.
    clean_env = dict(os.environ)
    clean_env["DISABLE_KAGGLE_CACHE"] = "1"
    for k in (
        "KAGGLE_KERNEL_RUN_TYPE",
        "KAGGLE_DATA_PROXY_TOKEN",
        "KAGGLE_DATA_PROXY_URL",
        "KAGGLE_DATA_PROXY_PROJECT",
        "KAGGLE_CACHE_MOUNT_FOLDER",
    ):
        clean_env.pop(k, None)
    cmd = [
        sys.executable,
        "-c",
        "import kagglehub, sys; print('__VOI_KAGGLEHUB_PATH__=' + str(kagglehub.dataset_download(sys.argv[1])))",
        str(slug),
    ]
    try:
        proc = subprocess.run(cmd, env=clean_env, capture_output=True, text=True, check=True)
    except Exception as exc2:
        raise RuntimeError(
            f"kagglehub download failed for {slug!r} "
            f"(initial={in_proc_err}, disable_cache={fallback1_err}, subprocess={exc2})"
        ) from exc2

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__VOI_KAGGLEHUB_PATH__="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(
        f"kagglehub subprocess download for {slug!r} did not emit __VOI_KAGGLEHUB_PATH__=: {proc.stdout!r}"
    )


def setup_notebook_run(
    run_mode: str | None = None,
    repo: Path | str | None = None,
    smoke_data_mode: str | None = None,
    reconstruct_pilot_from_legacy_seed: bool = True,
    train_seeds: list[int] | None = None,
    locked_manifest_path=None,
    reuse_seed17_dir=None,
    enforce_seed17_regression: bool | None = None,
    dataset: str | None = None,
    data_path=None,
    kaggle_dataset: str | None = None,
) -> dict:
    """One-call setup for Kaggle/local notebook runs (supports gtsrb, lisa_sign, and lisa_light)."""
    mode = run_mode or os.environ.get("VOI_RUN_MODE", "full")
    smoke_mode = smoke_data_mode or os.environ.get("VOI_SMOKE_DATA_MODE", "synthetic")
    eff_dataset = str(dataset or os.environ.get("VOI_DATASET", "gtsrb")).lower()
    allow_unverified = os.environ.get("VOI_ALLOW_UNVERIFIED_PILOT", "0") == "1"
    repo_path = Path(repo).resolve() if repo is not None else REPO

    env_seeds = _parse_seed_list_env(os.environ.get("VOI_TRAIN_SEEDS"))
    eff_seeds = train_seeds if train_seeds is not None else env_seeds
    eff_locked_manifest = locked_manifest_path or _clean_env_path("VOI_LOCKED_MANIFEST")
    eff_reuse_seed17 = reuse_seed17_dir or _clean_env_path("VOI_SEED17_RESULTS")
    env_enforce = os.environ.get("VOI_ENFORCE_SEED17_REGRESSION")
    eff_enforce = enforce_seed17_regression if enforce_seed17_regression is not None else (
        None if env_enforce is None or not env_enforce.strip() else (env_enforce.strip() == "1")
    )

    cfg_path = repo_path / f"configs/{eff_dataset}.yaml"
    if not cfg_path.is_file():
        cfg_path = repo_path / "configs/gtsrb.yaml"
    cfg_hint = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    data_env = _clean_env_path("VOI_DATA")
    if data_path is not None:
        data_arg = str(data_path)
    elif data_env:
        data_arg = data_env
    elif mode == "full" or smoke_mode == "dataset":
        kaggle_input = Path("/kaggle/input")
        found_in_input = False
        if kaggle_input.is_dir():
            try:
                resolve_dataset_root(kaggle_input, dataset=eff_dataset, cfg=cfg_hint)
                found_in_input = True
            except (ValueError, FileNotFoundError):
                found_in_input = False
        if found_in_input:
            data_arg = str(kaggle_input)
        elif os.environ.get("VOI_AUTO_DOWNLOAD_KAGGLEHUB", "1") == "1":
            slug = kaggle_dataset or _clean_env_path("VOI_KAGGLE_DATASET") or DEFAULT_KAGGLE_DATASETS.get(eff_dataset)
            if slug:
                try:
                    data_arg = download_kaggle_dataset(slug)
                    print(f"Downloaded dataset {slug!r} via kagglehub -> {data_arg}")
                except Exception as exc:
                    raise ValueError(
                        f"Dataset {eff_dataset!r} was not found under /kaggle/input and auto-download via "
                        f"kagglehub.dataset_download({slug!r}) failed ({exc}). "
                        f"Attach {slug!r} via Kaggle '+ Add Input' before 'Save & Run All', "
                        f"enable Internet for HTTP fallback, or set VOI_DATA."
                    ) from exc
            else:
                data_arg = str(kaggle_input)
        else:
            data_arg = str(kaggle_input)
    else:
        data_arg = None

    if data_arg is None or eff_dataset != "gtsrb":
        old_results_env = None
        pilot_manifest_env = None
        pilot_ids_sha_env = None
    else:
        old_results_env = _clean_env_path("VOI_OLD_RESULTS")
        pilot_manifest_env = _clean_env_path("VOI_PILOT_MANIFEST")
        pilot_ids_sha_env = (os.environ.get("VOI_PILOT_IDS_SHA") or "").strip() or None
        if old_results_env is None and pilot_manifest_env is None and Path("/kaggle/input").is_dir():
            for prov_file in sorted(Path("/kaggle/input").rglob("provenance.json")):
                cand = prov_file.parent
                if not (cand / "manifest.csv").is_file():
                    continue
                try:
                    if json.loads(prov_file.read_text(encoding="utf-8")).get("manifest_sha"):
                        old_results_env = str(cand)
                        pilot_manifest_env = str(cand / "manifest.csv")
                        break
                except Exception:
                    continue
        if old_results_env is not None and not (
            (Path(old_results_env) / "provenance.json").is_file()
            and (Path(old_results_env) / "manifest.csv").is_file()
        ):
            raise ValueError(
                f"VOI_OLD_RESULTS={old_results_env!r} must contain provenance.json and manifest.csv."
            )
        if pilot_manifest_env is not None and not Path(pilot_manifest_env).is_file():
            raise FileNotFoundError(f"VOI_PILOT_MANIFEST={pilot_manifest_env!r} not found.")

    if eff_dataset == "gtsrb":
        default_out = "/kaggle/working/results_proposal" if mode == "full" else "/kaggle/working/results_proposal_smoke"
    else:
        default_out = f"/kaggle/working/results_{eff_dataset}" if mode == "full" else f"/kaggle/working/results_{eff_dataset}_smoke"
    out_arg = _clean_env_path("VOI_PROPOSAL_OUT") or default_out

    ctx = stage0_setup_and_provenance(
        run_mode=mode,
        data_path=data_arg,
        out_dir=out_arg,
        config_path=cfg_path,
        smoke_data_mode=smoke_mode,
        old_results_dir=old_results_env,
        pilot_manifest_path=pilot_manifest_env,
        pilot_ids_sha=pilot_ids_sha_env,
        allow_unverified_pilot=allow_unverified,
        reconstruct_pilot_from_legacy_seed=reconstruct_pilot_from_legacy_seed,
        train_seeds=eff_seeds,
        locked_manifest_path=eff_locked_manifest,
        reuse_seed17_dir=eff_reuse_seed17,
        enforce_seed17_regression=eff_enforce,
    )
    print(
        f"Dataset={eff_dataset} | Mode={ctx['cfg']['run_mode']} | SmokeData={smoke_mode} | Device={ctx['device']} | "
        f"SplitSeed={ctx['cfg']['proposal']['split_seed']} | TrainSeeds={ctx['cfg']['proposal']['active_train_seeds']} | "
        f"Out={ctx['out_dir']} | GitSHA={ctx['provenance']['current_git_sha'][:10]} | "
        f"CodeSHA={ctx['code_sha'][:10]} | DataSHA={ctx['data_sha'][:10]}"
    )
    return ctx


def stage1_inventory_pilot_and_lock(ctx: dict) -> dict:
    """Stage 1: inventory source CSVs, handle optional GTSRB pilot exclusion, and lock 3-fold manifest & seeds."""
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    data_root = Path(ctx["data_root"])
    dataset = str(cfg.get("dataset", p_cfg.get("dataset", "gtsrb"))).lower()
    require_pilot = bool(p_cfg.get("require_pilot_exclusion", dataset == "gtsrb"))
    expected_pilot_count = int(p_cfg.get("expected_pilot_count", 261 if dataset == "gtsrb" else 0))
    is_full_strict = (cfg["run_mode"] == "full") and require_pilot and (not bool(p_cfg.get("allow_unverified_pilot", False)))
    allow_seed_recon = bool(p_cfg.get("reconstruct_pilot_from_legacy_seed", False))

    if dataset == "lisa_sign":
        pre_dedup_df, pre_excl_df, scan_meta = scan_lisa_sign_tracks_pre_dedup(data_root, cfg)
    elif dataset == "lisa_light":
        pre_dedup_df, pre_excl_df, scan_meta = scan_lisa_light_tracks_pre_dedup(data_root, cfg)
    else:
        pre_dedup_df, pre_excl_df, scan_meta = scan_tracks_pre_dedup(data_root, cfg)

    num_classes = int(scan_meta.get("num_classes", cfg.get("num_classes", 43)))
    cfg["num_classes"] = num_classes
    save_json(out_dir / "locked_config.json", _to_builtin(cfg))
    if scan_meta.get("class_mapping"):
        save_json(out_dir / "class_mapping.json", _to_builtin(scan_meta["class_mapping"]))

    if require_pilot:
        pilot_info = identify_pilot_tracks(
            data_root,
            cfg,
            pilot_manifest_path=ctx.get("pilot_manifest_path"),
            expected_pilot_sha=ctx.get("pilot_ids_sha"),
            expected_pilot_count=expected_pilot_count,
            pre_dedup_df=pre_dedup_df,
            old_results_dir=ctx.get("old_results_dir"),
            require_expected_count=is_full_strict,
            allow_seed_reconstruction=allow_seed_recon,
        )
        pilot_ok_for_full = bool(pilot_info["verified"]) or (
            allow_seed_recon and pilot_info["status"] == "reconstructed_from_legacy_seed"
        )
        if is_full_strict and (
            not pilot_ok_for_full
            or pilot_info["n_pilot"] != expected_pilot_count
            or not pilot_info["matches_expected_count"]
        ):
            raise ValueError(
                f"Full mode requires verified historical pilot exclusion list of exact count {expected_pilot_count} "
                "anchored by --pilot-ids-sha (VOI_PILOT_IDS_SHA) or a verified --old-results (VOI_OLD_RESULTS) "
                f"directory with provenance.json; got verified={pilot_info['verified']}, "
                f"status={pilot_info['status']}, n_pilot={pilot_info['n_pilot']}."
            )
    else:
        pilot_info = {
            "verified": True,
            "source": "not_applicable_non_gtsrb",
            "status": "not_applicable_non_gtsrb",
            "anchor_sources": [],
            "manifest_path": None,
            "legacy_split_seed": int(cfg.get("split_seed", 17)),
            "pilot_ids": [],
            "pilot_pixel_hashes": [],
            "pilot_inventory_records": [],
            "n_pilot": 0,
            "pilot_ids_sha": None,
            "matches_expected_count": True,
            "warning": None,
        }

    if ctx.get("locked_manifest_path") is not None:
        manifest_df, all_exclusions_df, rare_df, split_summary = load_and_verify_locked_proposal_manifest(
            ctx["locked_manifest_path"],
            pre_dedup_df=pre_dedup_df,
            pilot_info=pilot_info,
            cfg=cfg,
            exclusions_df=pre_excl_df,
        )
    else:
        manifest_df, all_exclusions_df, rare_df, split_summary = build_proposal_manifest(
            pre_dedup_df,
            pilot_info,
            cfg,
            exclusions_df=pre_excl_df,
            pre_dedup_df=pre_dedup_df,
        )

    # Zero-intersection audit between pilot tracks/images and evaluation pool.
    pilot_set = set(str(t) for t in pilot_info.get("pilot_ids", []))
    pool_set = set(manifest_df["track_id"].astype(str))
    track_inter = sorted(pilot_set & pool_set)
    if track_inter:
        raise AssertionError(f"Pilot track IDs leaked into pool: {track_inter[:5]}")
    pilot_pix = set(pilot_info.get("pilot_pixel_hashes", []))
    pool_pix = set(manifest_df["frame0_pixel_sha"].tolist()) | set(manifest_df["frame15_pixel_sha"].tolist())
    pix_inter = sorted(pilot_pix & pool_pix)
    if pix_inter:
        raise AssertionError(f"Pilot pixel hashes leaked into pool: {pix_inter[:5]}")

    if require_pilot:
        pilot_diff_df, pilot_cmp_stats = compare_pilot_ids_with_legacy_seed(data_root, cfg, pilot_info)
        pilot_audit = {
            **pilot_cmp_stats,
            "pool_n": int(len(manifest_df)),
            "pool_pilot_track_intersection": 0,
            "pool_pilot_pixel_hash_intersection": 0,
            "status_note": (
                "reconstructed_from_legacy_seed: deterministic reconstruction from legacy split_seed without external historical manifest."
                if pilot_info.get("status") == "reconstructed_from_legacy_seed"
                else f"source={pilot_info.get('source')}, verified={pilot_info.get('verified')}"
            ),
        }
        save_json(out_dir / "pilot_audit.json", _to_builtin(pilot_audit))
        if not pilot_diff_df.empty or pilot_info.get("source") == "historical_manifest":
            write_table(pilot_diff_df, out_dir / "pilot_id_diff.csv")
    else:
        pilot_audit = {
            "dataset": dataset,
            "pilot_source": "not_applicable_non_gtsrb",
            "pilot_status": "not_applicable_non_gtsrb",
            "n_active_pilot": 0,
            "pool_n": int(len(manifest_df)),
            "pool_pilot_track_intersection": 0,
            "pool_pilot_pixel_hash_intersection": 0,
            "status_note": f"not_applicable_non_gtsrb ({dataset})",
        }
        save_json(out_dir / "pilot_audit.json", _to_builtin(pilot_audit))

    # Build inventory summary & per-class counts consistently after pilot-first deduplication.
    pilot_rows_in_inv = pre_dedup_df[pre_dedup_df["track_id"].astype(str).isin(pilot_set)]
    valid_after_pilot_dedup = pd.concat(
        [pilot_rows_in_inv, manifest_df[pre_dedup_df.columns]], ignore_index=True
    ).drop_duplicates(subset=["track_id"])
    _, _, class_counts_df, inv_summary = _build_inventory_outputs(
        valid_after_pilot_dedup, all_exclusions_df.to_dict("records"), scan_meta
    )
    pool_cls_counts = manifest_df.groupby("class_id")["track_id"].nunique().to_dict() if not manifest_df.empty else {}
    class_counts_df["pool_tracks"] = class_counts_df["class_id"].map(lambda c: int(pool_cls_counts.get(int(c), 0)))
    if scan_meta.get("class_mapping"):
        cmap = scan_meta["class_mapping"]
        class_counts_df["class_name"] = class_counts_df["class_id"].map(lambda c: cmap.get(str(int(c)), str(c)))
    inv_summary.update(split_summary)
    inv_summary["dataset"] = dataset
    inv_summary["num_classes"] = num_classes
    if scan_meta.get("track_association_mode") is not None:
        inv_summary["track_association_mode"] = scan_meta["track_association_mode"]
    if scan_meta.get("track_association_summary") is not None:
        inv_summary["track_association_summary"] = scan_meta["track_association_summary"]
    inv_summary["pilot_info"] = {
        k: v for k, v in pilot_info.items() if k not in ("pilot_ids", "pilot_pixel_hashes", "pilot_inventory_records")
    }
    inv_summary["pilot_audit"] = pilot_audit

    write_table(manifest_df, out_dir / "manifest.csv")
    write_table(all_exclusions_df, out_dir / "inventory_exclusions.csv")
    write_table(class_counts_df, out_dir / "inventory_class_counts.csv")
    write_table(rare_df, out_dir / "rare_class_exceptions.csv")
    pilot_audit_recs = pilot_info.get("pilot_inventory_records") or []
    if pilot_audit_recs:
        pilot_excl_df = pd.DataFrame(pilot_audit_recs)
    else:
        pilot_excl_df = pd.DataFrame({"track_id": pilot_info.get("pilot_ids", [])})
    pilot_excl_df["pilot_ids_sha"] = pilot_info.get("pilot_ids_sha")
    pilot_excl_df["pilot_status"] = pilot_info.get("status")
    pilot_excl_df["pilot_source"] = pilot_info.get("source")
    pilot_excl_df["legacy_split_seed"] = int(pilot_info.get("legacy_split_seed", cfg.get("split_seed", 17)))
    pilot_excl_df.to_csv(out_dir / "pilot_excluded_ids.csv", index=False)
    save_json(out_dir / "inventory_summary.json", _to_builtin(inv_summary))

    manifest_sha = digest(manifest_df.to_dict("records"))
    tie_map_sha = digest(
        manifest_df[["track_id", "tie_break_key"]].sort_values("track_id").to_dict("records")
    )
    lock_payload = _to_builtin({
        "dataset": dataset,
        "num_classes": num_classes,
        "run_mode": cfg["run_mode"],
        "historical_commit_sha": p_cfg["historical_commit_sha"],
        "code_sha": ctx["code_sha"],
        "config_sha": ctx["config_sha"],
        "data_sha": ctx["data_sha"],
        "manifest_sha": manifest_sha,
        "manifest_source": split_summary.get("manifest_source", "generated_from_split_seed"),
        "tie_map_sha": tie_map_sha,
        "pilot_ids_sha": pilot_info.get("pilot_ids_sha"),
        "pilot_verified": bool(pilot_info.get("verified")),
        "n_pilot_excluded": int(pilot_info.get("n_pilot", 0)),
        "outer_folds": int(p_cfg["outer_folds"]),
        "split_seed": int(p_cfg["split_seed"]),
        "primary_seed": int(p_cfg["primary_seed"]),
        "train_seeds": [int(s) for s in p_cfg["active_train_seeds"]],
        "tie_break_seed": int(p_cfg["tie_break_seed"]),
        "bootstrap_seed": int(p_cfg["bootstrap_seed"]),
        "primary_fusion": str(p_cfg["primary_fusion"]),
        "defer_budget": float(p_cfg["defer_budget"]),
        "alpha_grid": [float(a) for a in p_cfg["alpha_grid"]],
        "alpha_tie_rule": str(p_cfg["alpha_tie_rule"]),
        "primary_endpoint": {"router_a": "g1_roi", "router_b": "margin", "condition": "clean_clean", "budget": 0.10},
        "eval_conditions": p_cfg["eval_conditions"],
        "fold_test_sizes": split_summary["fold_test_sizes"],
    })
    lock_sha = digest(lock_payload)
    lock_path = out_dir / "protocol_lock.json"
    if lock_path.is_file():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("protocol_lock_sha") != lock_sha:
            raise ValueError(
                f"Existing protocol_lock.json at {lock_path} does not match current setup. "
                "Use a new output directory for a modified protocol/data/code."
            )
    else:
        save_json(lock_path, {"protocol_lock_sha": lock_sha, "payload": lock_payload})

    return {
        "manifest_df": manifest_df,
        "exclusions_df": all_exclusions_df,
        "class_counts_df": class_counts_df,
        "rare_exceptions_df": rare_df,
        "inventory_summary": inv_summary,
        "pilot_info": pilot_info,
        "pilot_audit": pilot_audit,
        "manifest_sha": manifest_sha,
        "protocol_lock_sha": lock_sha,
    }


def _load_pilot_clean_logits(
    data_root: Path,
    pilot_table: pd.DataFrame,
    cfg: dict,
    old_results_dir: Path | None,
    checkpoints_dir: Path | None,
    device: torch.device,
) -> tuple[dict | None, str]:
    """Load verified historical clean F0/F15 logits aligned strictly by track_id."""
    seed = int(cfg["proposal"]["primary_seed"])
    if old_results_dir is not None and (old_results_dir / "provenance.json").is_file() and (old_results_dir / "protocol.json").is_file():
        old_prov = json.loads((old_results_dir / "provenance.json").read_text(encoding="utf-8"))
        old_proto = json.loads((old_results_dir / "protocol.json").read_text(encoding="utf-8"))
        old_cfg = old_proto.get("config", {})
        for k in ("image_size", "crop", "normalize_mean", "normalize_std"):
            if k in old_cfg and old_cfg[k] != cfg.get(k):
                return None, f"preprocessing_mismatch_{k}"

        old_man_path = old_results_dir / "manifest.csv"
        if not old_man_path.is_file():
            return None, "missing_historical_manifest"
        old_man = read_manifest_csv(old_man_path)
        if not set(COLUMNS).issubset(old_man.columns):
            return None, "invalid_historical_manifest_columns"
        old_man_sha = digest(old_man[COLUMNS].to_dict("records"))
        if not old_prov.get("manifest_sha") or old_man_sha != old_prov["manifest_sha"]:
            return None, "historical_manifest_sha_mismatch"

        if pilot_table["track_id"].duplicated().any() or old_man["track_id"].duplicated().any():
            return None, "duplicate_track_id_in_pilot_manifest"
        if len(pilot_table) != len(old_man) or set(pilot_table["track_id"].astype(str)) != set(old_man["track_id"].astype(str)):
            return None, "pilot_manifest_membership_mismatch"

        curr_sha = digest(pilot_table[COLUMNS].to_dict("records"))
        if curr_sha == old_prov["manifest_sha"]:
            reindex_pos = None
        else:
            old_aligned = old_man.set_index("track_id").reindex(pilot_table["track_id"].astype(str))
            for col in ("class_id", "frame0", "frame15", "split"):
                if not old_aligned[col].astype(str).reset_index(drop=True).equals(
                    pilot_table[col].astype(str).reset_index(drop=True)
                ):
                    return None, f"pilot_manifest_column_mismatch_{col}"
            if not np.allclose(
                old_aligned["log_roi_area"].astype(float).to_numpy(),
                pilot_table["log_roi_area"].astype(float).to_numpy(),
                rtol=1e-6,
                atol=1e-9,
            ):
                return None, "pilot_manifest_column_mismatch_log_roi_area"
            old_pos = {tid: idx for idx, tid in enumerate(old_man["track_id"].astype(str))}
            reindex_pos = np.asarray([old_pos[tid] for tid in pilot_table["track_id"].astype(str)], dtype=np.int64)

        n_old = len(old_man)
        old_ckpt_info = old_prov.get("checkpoints", {}).get(str(seed), {})
        old_ckpt_sha = old_ckpt_info.get("sha256")
        if old_ckpt_sha:
            old_key = {
                "run": old_prov["identity"],
                "config": old_prov["config_sha"],
                "split": old_prov["manifest_sha"],
                "seed": seed,
                "checkpoint": old_ckpt_sha,
                "corruption": old_cfg.get("corruption_version", cfg["corruption_version"]),
                "features": "roi-lap-lc-v1",
            }
            cache_dir = old_results_dir / "cache" / str(seed)
            out_cache = {}
            ok = True
            for frame in (0, 15):
                k_hex = digest([old_key, frame, "clean"])
                npz_p = cache_dir / f"{k_hex}.npz"
                if not npz_p.is_file():
                    ok = False
                    break
                with np.load(npz_p, allow_pickle=False) as d:
                    if str(d["key"]) != k_hex or d["logits"].shape != (n_old, 43):
                        ok = False
                        break
                    arr = np.asarray(d["logits"], dtype=np.float32)
                    out_cache[(frame, "clean")] = arr if reindex_pos is None else arr[reindex_pos]
            if ok:
                return out_cache, "reused_historical_logits"

        # Try regenerating from verified historical checkpoint on a single device.
        split_sha = old_prov["manifest_sha"]
        from .backbone import Frames, checkpoint_meta
        from torch.utils.data import DataLoader

        cand_paths = []
        if checkpoints_dir is not None:
            cand_paths.append(Path(checkpoints_dir) / f"seed-{seed}.pt")
        cand_paths.extend(sorted((old_results_dir / "cache" / str(seed)).glob("resnet18-*.pt")))
        meta_expected = checkpoint_meta(cfg, split_sha, seed)
        for cp in cand_paths:
            if not cp.is_file():
                continue
            state = torch.load(cp, weights_only=True, map_location="cpu")
            if state.get("meta") != meta_expected:
                continue
            model = make_model(cfg, False)
            model.load_state_dict(state["state_dict"], strict=True)
            model = model.to(device).eval()
            out_cache = {}
            with torch.inference_mode():
                for frame in (0, 15):
                    ds = Frames(data_root, pilot_table[f"frame{frame}"], pilot_table["class_id"], "clean", cfg)
                    logits_list = [model(x.to(device)).cpu().numpy() for x, _, _ in DataLoader(ds, batch_size=64)]
                    out_cache[(frame, "clean")] = np.concatenate(logits_list).astype(np.float32)
            return out_cache, "regenerated_from_historical_checkpoint"

    return None, "pilot_artifacts_unavailable"


def run_pilot_clean_replay(
    data_root: Path,
    cfg: dict,
    out_dir: Path,
    old_results_dir: Path | None = None,
    pilot_manifest_path: Path | None = None,
    checkpoints_dir: Path | None = None,
    device: torch.device | None = None,
    pool_n: int | None = None,
    override_clean_logits: dict | None = None,
) -> dict:
    """Run clean-only pilot replay (k=26 on 261 tracks) strictly separated under pilot_replay/."""
    pilot_dir = Path(out_dir) / "pilot_replay"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    man_path = pilot_manifest_path or (old_results_dir / "manifest.csv" if old_results_dir else None)
    if man_path is None or not Path(man_path).is_file():
        status = {"status": "pilot_artifacts_unavailable", "reason": "missing_pilot_manifest"}
        save_json(pilot_dir / "pilot_status.json", status)
        return status

    pilot_man = read_manifest_csv(man_path)
    required_cols = {"class_id", "track_id", "frame0", "frame15", "log_roi_area", "split"}
    if not required_cols.issubset(pilot_man.columns):
        status = {"status": "pilot_artifacts_unavailable", "reason": "invalid_pilot_manifest_columns"}
        save_json(pilot_dir / "pilot_status.json", status)
        return status

    # Attach original image crop area from pre-dedup inventory when available.
    pre_df, _, _ = scan_tracks_pre_dedup(data_root, cfg)
    crop_lookup = pre_df.set_index("track_id")["log_crop_area"].to_dict() if not pre_df.empty else {}
    pilot_man["log_crop_area"] = [
        float(crop_lookup.get(tid, np.log(float(cfg["image_size"]) ** 2)))
        for tid in pilot_man["track_id"].astype(str)
    ]

    dev = device or torch.device("cpu")
    if override_clean_logits is not None:
        logits_cache, source_mode = override_clean_logits, "provided_clean_logits"
    else:
        logits_cache, source_mode = _load_pilot_clean_logits(
            Path(data_root), pilot_man, cfg, old_results_dir, checkpoints_dir, dev
        )
    if logits_cache is None:
        status = {"status": "pilot_artifacts_unavailable", "reason": source_mode}
        save_json(pilot_dir / "pilot_status.json", status)
        return status

    z0 = logits_cache[(0, "clean")]
    z15 = logits_cache[(15, "clean")]
    feat_df = extract_frame0_features(z0)
    targ_df = compute_fusion_targets(z0, z15, pilot_man["class_id"].to_numpy(dtype=np.int64), fusion_mode="mean")
    tie_seed = int(cfg["proposal"]["tie_break_seed"])
    pilot_full = pd.concat([pilot_man.reset_index(drop=True), feat_df, targ_df], axis=1)
    pilot_full["condition"] = "clean_clean"
    pilot_full["tie_break_key"] = [anonymous_tie_key(t, tie_seed) for t in pilot_full["track_id"].astype(str)]

    dev_fit = pilot_full[pilot_full["split"] == "dev_fit"].reset_index(drop=True)
    dev_cal = pilot_full[pilot_full["split"] == "dev_cal"].reset_index(drop=True)
    eval_df = pilot_full[pilot_full["split"] == "eval"].reset_index(drop=True)
    if dev_fit.empty or dev_cal.empty or eval_df.empty:
        status = {"status": "pilot_artifacts_unavailable", "reason": "empty_pilot_split"}
        save_json(pilot_dir / "pilot_status.json", status)
        return status

    seed = int(cfg["proposal"]["primary_seed"])
    bundle, alpha_recs = fit_proposal_routers(dev_fit, dev_cal, cfg, fold=-1, seed=seed)
    eval_scores = bundle.score_frame0(eval_df)
    for k_name, arr in eval_scores.items():
        eval_df[f"score_{k_name}"] = arr
    eval_df["fold"] = -1

    # 1. Separate historical-vs-new tie-break replay using identical calibrated scores.
    pilot_routers = ("margin", "g0", "g1_roi", "ridge_crop")
    k_pilot = budget_k(len(eval_df), float(cfg["proposal"]["defer_budget"]))
    y_ev = eval_df["class_id"].to_numpy(dtype=np.int64)
    p0_ok = (eval_df["p0"].to_numpy(dtype=np.int64) == y_ev).astype(np.int64)
    pf_ok = (eval_df["pf"].to_numpy(dtype=np.int64) == y_ev).astype(np.int64)
    ids_ev = eval_df["track_id"].to_numpy()
    tk_ev = eval_df["tie_break_key"].to_numpy()

    tie_rows = []
    for r_key in pilot_routers:
        sc = eval_scores[r_key]
        # Old tie-break: lexicographical track_id string order (matching old calibration/online).
        order_old = sorted(zip(sc, [str(t) for t in ids_ev]), key=lambda a: (-a[0], a[1]))
        if k_pilot == 0:
            m_old = np.zeros(len(eval_df), dtype=bool)
            ties_boundary = 0
        else:
            cutoff_val, tie_str = order_old[k_pilot - 1]
            ties_boundary = int(np.sum(np.isclose(sc, cutoff_val, rtol=0.0, atol=1e-12)))
            m_old = (sc > cutoff_val) | ((sc == cutoff_val) & (np.asarray([str(t) for t in ids_ev]) <= tie_str))
        m_new = select_topk_mask(sc, ids_ev, k_pilot, tie_keys=tk_ev)
        c_old = np.where(m_old, pf_ok, p0_ok)
        c_new = np.where(m_new, pf_ok, p0_ok)
        tie_rows.append({
            "router": r_key,
            "n_eval": int(len(eval_df)),
            "k": int(k_pilot),
            "n_ties_at_boundary": ties_boundary,
            "n_switched_tracks": int(np.sum(m_old != m_new)),
            "delta_cnn_passes": int(m_new.sum()) - int(m_old.sum()),
            "delta_correct": int(c_new.sum()) - int(c_old.sum()),
            "acc_old_tie_pct": 100.0 * float(c_old.mean()),
            "acc_new_tie_pct": 100.0 * float(c_new.mean()),
        })
    tie_df = pd.DataFrame(tie_rows)
    write_table(tie_df, pilot_dir / "pilot_tiebreak_replay.csv")

    # 2. Clean pilot benchmark table at k = budget_k(N_eval, 0.10) (= 26 on 261).
    clean_pilot_df = evaluate_proposal_fixed_budget(
        eval_df,
        budgets=(float(cfg["proposal"]["defer_budget"]),),
        router_keys=("confidence", "margin", "g0", "g1_roi", "ridge_crop"),
        group_col="fold",
    )
    write_table(clean_pilot_df, pilot_dir / "pilot_clean_k26.csv")
    write_table(pd.DataFrame(alpha_recs), pilot_dir / "pilot_alpha_selection.csv")

    # 3. Pairwise disagreement + budget screening rule + projected CI width at real pool N.
    pair_rows = []
    cmp_margin = compare_router_pair_fixed_budget(eval_df, "g1_roi", "margin", budget=float(cfg["proposal"]["defer_budget"]), condition="clean_clean", group_col="fold")
    cmp_g0 = compare_router_pair_fixed_budget(eval_df, "g1_roi", "g0", budget=float(cfg["proposal"]["defer_budget"]), condition="clean_clean", group_col="fold")
    net_vs_margin = cmp_margin["sum_g_only_a"] - cmp_margin["sum_g_only_b"]
    net_vs_g0 = cmp_g0["sum_g_only_a"] - cmp_g0["sum_g_only_b"]
    screening_pass = bool(net_vs_margin >= 3 and net_vs_g0 > 0)

    proj_n = int(pool_n or len(eval_df))
    for label, cmp_res in [("g1_roi_vs_margin", cmp_margin), ("g1_roi_vs_g0", cmp_g0)]:
        # Correctness disagreement rate across all N eval tracks.
        m_a = select_topk_mask(eval_scores[cmp_res["router_a"]], ids_ev, k_pilot, tie_keys=tk_ev)
        m_b = select_topk_mask(eval_scores[cmp_res["router_b"]], ids_ev, k_pilot, tie_keys=tk_ev)
        c_a = np.where(m_a, pf_ok, p0_ok)
        c_b = np.where(m_b, pf_ok, p0_ok)
        p_dis = float(np.mean(c_a != c_b))
        # Projected 95% CI half-width at pool_n: 1.96 * sqrt(p_dis / proj_n) * 100 pp.
        proj_hw_pp = float(1.96 * np.sqrt(max(0.0, p_dis) / max(1, proj_n)) * 100.0)
        pair_rows.append({
            "comparison": label,
            "n_pilot": int(len(eval_df)),
            "k": int(k_pilot),
            "only_a_selected": cmp_res["only_a_selected"],
            "only_b_selected": cmp_res["only_b_selected"],
            "only_a_fixed": cmp_res["only_a_fixed"],
            "only_a_introduced": cmp_res["only_a_introduced"],
            "only_b_fixed": cmp_res["only_b_fixed"],
            "only_b_introduced": cmp_res["only_b_introduced"],
            "net_correct_diff": int(cmp_res["sum_g_only_a"] - cmp_res["sum_g_only_b"]),
            "diff_pp": cmp_res["diff_pp"],
            "disagreement_rate_accuracy": p_dis,
            "projected_pool_n": proj_n,
            "projected_ci95_half_width_pp": proj_hw_pp,
            "screening_pass_budget_heuristic": screening_pass,
            "screening_role": "budget_allocation_only_not_h1",
        })
    pair_df = pd.DataFrame(pair_rows)
    write_table(pair_df, pilot_dir / "pilot_pairwise_disagreement.csv")

    status = {
        "status": "completed",
        "source_mode": source_mode,
        "n_eval": int(len(eval_df)),
        "k": int(k_pilot),
        "net_vs_margin": int(net_vs_margin),
        "net_vs_g0": int(net_vs_g0),
        "screening_pass_budget_heuristic": screening_pass,
        "pilot_dir": str(pilot_dir),
    }
    save_json(pilot_dir / "pilot_status.json", status)
    return status


def _fold_dir(work_dir: Path, seed: int, fold_id: int) -> Path:
    """Dedicated output directory per (train_seed, fold) so checkpoints/logits/preds never collide."""
    return Path(work_dir) / "folds" / f"seed_{int(seed)}" / f"fold_{int(fold_id)}"


def _resolve_external_seed_checkpoint(reuse_dir: Path | None, seed: int, fold_id: int) -> tuple[Path | None, str | None]:
    """Locate an external checkpoint for (seed, fold) in either seed-nested or legacy flat layout."""
    if reuse_dir is None:
        return None, None
    base = Path(reuse_dir)
    candidates = [
        base / "folds" / f"seed_{int(seed)}" / f"fold_{int(fold_id)}",
        base / "folds" / f"fold_{int(fold_id)}",
    ]
    for fdir in candidates:
        ckpt = fdir / "checkpoint.pt"
        if ckpt.is_file():
            expected_sha = None
            done_p = fdir / "fold_done.json"
            if done_p.is_file():
                try:
                    done = json.loads(done_p.read_text(encoding="utf-8"))
                    if done.get("seed") is not None and int(done["seed"]) != int(seed):
                        continue
                    expected_sha = done.get("checkpoint_sha")
                except Exception:
                    expected_sha = None
            return ckpt, expected_sha
    return None, None


def _fold_required_files(fold_dir: Path) -> list[Path]:
    return [
        fold_dir / "checkpoint.pt",
        fold_dir / "fold_routers.json",
        fold_dir / "fold_rules.json",
        fold_dir / "fold_alpha_selection.csv",
        fold_dir / "dev_fit_tracks.parquet",
        fold_dir / "cal_tracks.parquet",
        fold_dir / "oof_tracks.parquet",
    ]


def _is_fold_complete(fold_dir: Path, expected_lock_sha: str) -> bool:
    done_path = fold_dir / "fold_done.json"
    if not done_path.is_file():
        return False
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if done.get("protocol_lock_sha") != expected_lock_sha:
        return False
    return all(p.is_file() for p in _fold_required_files(fold_dir))


def run_fold_worker(work_dir: Path, fold_id: int, device_str: str = "cpu", seed: int | None = None) -> dict:
    """Train/resume/reuse one (seed, fold), cache logits, fit clean routers, and write OOF predictions."""
    work_dir = Path(work_dir).resolve()
    cfg = json.loads((work_dir / "locked_config.json").read_text(encoding="utf-8"))
    prov = json.loads((work_dir / "provenance.json").read_text(encoding="utf-8"))
    lock = json.loads((work_dir / "protocol_lock.json").read_text(encoding="utf-8"))
    manifest_df = read_manifest_csv(work_dir / "manifest.csv")

    lock_sha = lock["protocol_lock_sha"]
    p_cfg = cfg["proposal"]
    seed_val = int(p_cfg["primary_seed"]) if seed is None else int(seed)
    fold_dir = _fold_dir(work_dir, seed_val, int(fold_id))
    fold_dir.mkdir(parents=True, exist_ok=True)
    if _is_fold_complete(fold_dir, lock_sha):
        return json.loads((fold_dir / "fold_done.json").read_text(encoding="utf-8"))

    role_col = f"fold_{int(fold_id)}_role"
    tr_fit = manifest_df[manifest_df[role_col] == "backbone_train"].reset_index(drop=True)
    tr_val = manifest_df[manifest_df[role_col] == "backbone_val"].reset_index(drop=True)
    dev_fit_tbl = manifest_df[manifest_df[role_col] == "dev_fit"].reset_index(drop=True)
    dev_cal_tbl = manifest_df[manifest_df[role_col] == "dev_cal"].reset_index(drop=True)
    test_tbl = manifest_df[manifest_df[role_col] == "test"].reset_index(drop=True)

    # Disjointness guard.
    role_sets = [set(df["track_id"].astype(str)) for df in (tr_fit, tr_val, dev_fit_tbl, dev_cal_tbl, test_tbl)]
    for i in range(len(role_sets)):
        for j in range(i + 1, len(role_sets)):
            if not role_sets[i].isdisjoint(role_sets[j]):
                raise AssertionError(f"Track overlap inside fold {fold_id} between roles {i} and {j}")

    device = torch.device(device_str)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    data_root = Path(prov["data_root"])
    meta = fold_checkpoint_meta(
        cfg,
        fold_id=int(fold_id),
        seed=seed_val,
        train_ids=tr_fit["track_id"].tolist(),
        val_ids=tr_val["track_id"].tolist(),
        code_sha=prov["code_sha"],
        config_sha=prov["config_sha"],
        data_sha=prov["data_sha"],
    )

    ext_ckpt_path, ext_expected_sha = (None, None)
    if seed_val == int(p_cfg["primary_seed"]) and prov.get("reuse_seed17_dir"):
        ext_ckpt_path, ext_expected_sha = _resolve_external_seed_checkpoint(
            Path(prov["reuse_seed17_dir"]), seed_val, int(fold_id)
        )

    def _progress(stage, eta):
        if stage is not None:
            print(f"[seed {seed_val} fold {fold_id} @ {device}] {stage} (eta={eta:.1f}s)", flush=True)

    model, ckpt_sha, ckpt_path, train_stats = prepare_fold_model(
        data_root, tr_fit, tr_val, cfg, int(fold_id), seed_val, meta, device, fold_dir, _progress,
        external_checkpoint_path=ext_ckpt_path,
        external_expected_sha=ext_expected_sha,
    )

    eval_conds = dict(p_cfg["eval_conditions"])
    dev_conds = dict(p_cfg["dev_conditions"])
    all_conds = {**dev_conds, **eval_conds}
    req_pairs = _required_frame_mode_pairs(all_conds)

    # Cache logits per (seed, fold, frame, mode) strictly for dev + test tracks.
    infer_mask = manifest_df[role_col].isin(["dev_fit", "dev_cal", "test"]).to_numpy()
    infer_tbl = manifest_df[infer_mask].reset_index(drop=True)
    cache_identity = {
        "protocol_lock_sha": lock_sha,
        "seed": int(seed_val),
        "checkpoint_sha": ckpt_sha,
        "code_sha": prov["code_sha"],
        "config_sha": prov["config_sha"],
        "data_sha": prov["data_sha"],
        "corruption_version": cfg["corruption_version"],
        "image_size": int(cfg["image_size"]),
    }
    cache_dir = fold_dir / "cache"
    cache = {}
    for frame, mode in req_pairs:
        cache[(int(frame), str(mode))] = cached_fold_frames(
            data_root, infer_tbl, model, device, cfg, cache_dir, cache_identity,
            int(fold_id), int(frame), str(mode), lambda: None, with_quality=False, seed=seed_val,
        )

    def _build_condition_frame(split_name: str, cond_name: str, m0: str, m15: str) -> pd.DataFrame:
        sub_idx = infer_tbl[role_col].eq(split_name).to_numpy()
        sub = infer_tbl[sub_idx].reset_index(drop=True)
        z0 = cache[(0, str(m0))][0][sub_idx]
        z15 = cache[(15, str(m15))][0][sub_idx]
        feat_df = extract_frame0_features(z0)
        targ_df = compute_fusion_targets(
            z0, z15, sub["class_id"].to_numpy(dtype=np.int64), fusion_mode=str(p_cfg["primary_fusion"])
        )
        out = pd.concat([sub, feat_df, targ_df], axis=1)
        out["fold"] = int(fold_id)
        out["role"] = str(split_name)
        out["seed"] = int(seed_val)
        out["condition"] = str(cond_name)
        if "roi_source" not in out.columns:
            out["roi_source"] = ROI_SOURCE_GT
        return out

    dev_fit_clean = _build_condition_frame("dev_fit", "clean_clean", "clean", "clean")
    dev_cal_clean = _build_condition_frame("dev_cal", "clean_clean", "clean", "clean")

    # Fit all Ridge router variants (protocol + exploratory interactions) on clean dev_fit, alpha on clean dev_cal.
    bundle, alpha_recs = fit_proposal_routers(dev_fit_clean, dev_cal_clean, cfg, fold=int(fold_id), seed=seed_val)
    save_json(fold_dir / "fold_routers.json", _to_builtin(bundle.to_dict()))
    write_table(pd.DataFrame(alpha_recs), fold_dir / "fold_alpha_selection.csv")

    fit_scores = bundle.score_frame0(dev_fit_clean)
    for k_name, arr in fit_scores.items():
        dev_fit_clean[f"score_{k_name}"] = arr
    write_table(dev_fit_clean, fold_dir / "dev_fit_tracks.parquet")

    cal_scores = bundle.score_frame0(dev_cal_clean)
    for k_name, arr in cal_scores.items():
        dev_cal_clean[f"score_{k_name}"] = arr
    write_table(dev_cal_clean, fold_dir / "cal_tracks.parquet")

    # Lock 10% online threshold rules strictly from clean dev_cal.
    online_routers = tuple(p_cfg.get("rq3_online_routers", ["confidence", "margin", "g0", "g1_roi"]))
    rules = build_proposal_online_rules(dev_cal_clean, cfg, router_keys=online_routers)
    save_json(fold_dir / "fold_rules.json", _to_builtin([asdict(r) for r in rules]))

    # Score out-of-fold test tracks across all configured evaluation conditions.
    oof_blocks = []
    for cond_name, (m0, m15) in eval_conds.items():
        blk = _build_condition_frame("test", cond_name, m0, m15)
        sc_map = bundle.score_frame0(blk)
        for k_name, arr in sc_map.items():
            blk[f"score_{k_name}"] = arr
        blk["confidence_score"] = sc_map["confidence"]
        blk["margin_score"] = sc_map["margin"]
        blk["g0_mean"] = sc_map["g0"]
        blk["g1_roi_mean"] = sc_map["g1_roi"]
        oof_blocks.append(blk)

    oof_df = pd.concat(oof_blocks, ignore_index=True)
    write_table(oof_df, fold_dir / "oof_tracks.parquet")

    # Verify all required files exist before writing completion marker.
    for req_p in _fold_required_files(fold_dir):
        if not req_p.is_file():
            raise AssertionError(f"Seed {seed_val} fold {fold_id} missing expected output file {req_p}")

    done_payload = _to_builtin({
        "fold": int(fold_id),
        "seed": int(seed_val),
        "device": str(device),
        "protocol_lock_sha": lock_sha,
        "checkpoint_sha": ckpt_sha,
        "checkpoint_path": str(ckpt_path),
        "reused_checkpoint": bool(train_stats.get("reused_from_checkpoint", False)),
        "train_stats": train_stats,
        "selected_alphas": bundle.selected_alphas,
        "n_test_tracks": int(len(test_tbl)),
        "completed_at_epoch_s": float(time.time()),
    })
    save_json(fold_dir / "fold_done.json", done_payload)
    return done_payload


def verify_seed17_regression(out_dir: Path, primary_seed: int = 17, budget: float = 0.10, outer_folds: int = 3) -> dict:
    """Verify seed-17 reference numbers before launching additional training seeds."""
    out_dir = Path(out_dir)
    oof_parts = []
    for f_id in range(int(outer_folds)):
        p = _fold_dir(out_dir, int(primary_seed), f_id) / "oof_tracks.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Missing seed-{primary_seed} fold {f_id} OOF parquet at {p}")
        oof_parts.append(pd.read_parquet(p))
    oof_17 = pd.concat(oof_parts, ignore_index=True)
    clean_17 = oof_17[oof_17["condition"] == "clean_clean"].copy()

    fixed_17 = evaluate_proposal_fixed_budget(
        clean_17, budgets=(float(budget),), router_keys=PROPOSAL_ALL_ROUTERS, group_col="fold"
    )
    fc_17 = build_rq1_fold_contrasts(fixed_17, budget=float(budget), condition="clean_clean", group_col="fold")
    fc_folds = fc_17[fc_17["fold"] != "pooled"]
    fc_pool = fc_17[fc_17["fold"] == "pooled"].iloc[0]

    ov_pair = compare_router_pair_fixed_budget(
        clean_17, "g1_roi", "confidence", budget=float(budget), condition="clean_clean", group_col="fold"
    )
    k_by_fold = [int(v) for v in fc_folds["k"].tolist()]
    n_tracks = int(fc_pool["n_tracks"])
    k_total = int(fc_pool["k"])
    roi_minus_margin = int(round(float(fc_pool["roi_minus_margin_net_gain"])))
    roi_minus_g0 = int(round(float(fc_pool["roi_minus_g0_net_gain"])))
    both_sel = int(ov_pair["both_selected"])
    only_sel = int(ov_pair["only_a_selected"])

    matches_ref = bool(
        n_tracks == 1046
        and k_total == 105
        and k_by_fold == [35, 35, 35]
        and roi_minus_margin == -7
        and roi_minus_g0 == 2
        and both_sel == 83
        and only_sel == 22
    )
    result = {
        "primary_seed": int(primary_seed),
        "n_tracks": n_tracks,
        "k_total": k_total,
        "k_by_fold": k_by_fold,
        "roi_minus_margin_net_gain": roi_minus_margin,
        "roi_minus_g0_net_gain": roi_minus_g0,
        "roi_vs_confidence_both_selected": both_sel,
        "roi_vs_confidence_only_one_side": only_sel,
        "expected_reference": {
            "n_tracks": 1046,
            "k_total": 105,
            "k_by_fold": [35, 35, 35],
            "roi_minus_margin_net_gain": -7,
            "roi_minus_g0_net_gain": 2,
            "roi_vs_confidence_both_selected": 83,
            "roi_vs_confidence_only_one_side": 22,
        },
        "matches_reference": matches_ref,
    }
    save_json(out_dir / "seed17_regression_check.json", _to_builtin(result))
    return result


def _run_seed_folds(out_dir: Path, seed_val: int, outer_folds: int, lock_sha: str, device: torch.device):
    """Run/resume all pending folds for one seed (T4x2 parallel if available)."""
    pending = [f for f in range(outer_folds) if not _is_fold_complete(_fold_dir(out_dir, seed_val, f), lock_sha)]
    if not pending:
        return
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus >= 2 and len(pending) >= 2:
        env = os.environ.copy()
        src_path = str(REPO / "src")
        env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        queue = list(pending)
        active: dict[int, tuple[int, subprocess.Popen]] = {}
        for gpu_idx in (0, 1):
            if queue:
                f_id = queue.pop(0)
                cmd = [
                    sys.executable, "-m", "voi.proposal_pipeline",
                    "--worker-fold", str(f_id),
                    "--worker-seed", str(seed_val),
                    "--work-dir", str(out_dir),
                    "--device", f"cuda:{gpu_idx}",
                ]
                active[gpu_idx] = (f_id, subprocess.Popen(cmd, env=env))
        while active:
            finished_gpu = None
            for gpu_idx, (f_id, proc) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        raise RuntimeError(f"Seed {seed_val} fold worker {f_id} on cuda:{gpu_idx} exited with code {rc}")
                    finished_gpu = gpu_idx
                    break
            if finished_gpu is not None:
                del active[finished_gpu]
                if queue:
                    next_f = queue.pop(0)
                    cmd = [
                        sys.executable, "-m", "voi.proposal_pipeline",
                        "--worker-fold", str(next_f),
                        "--worker-seed", str(seed_val),
                        "--work-dir", str(out_dir),
                        "--device", f"cuda:{finished_gpu}",
                    ]
                    active[finished_gpu] = (next_f, subprocess.Popen(cmd, env=env))
            else:
                time.sleep(1.0)
    else:
        for f_id in pending:
            run_fold_worker(out_dir, f_id, str(device), seed=seed_val)


def stage2_pilot_replay_and_train_folds(ctx: dict, s1: dict) -> dict:
    """Stage 2: pilot replay, seed-17 regression gate, and multi-seed 3-fold training/reuse."""
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    data_root = Path(ctx["data_root"])
    lock_sha = s1["protocol_lock_sha"]

    dataset = str(cfg.get("dataset", p_cfg.get("dataset", "gtsrb"))).lower()
    if dataset == "gtsrb":
        pilot_res = run_pilot_clean_replay(
            data_root=data_root,
            cfg=cfg,
            out_dir=out_dir,
            old_results_dir=ctx.get("old_results_dir"),
            pilot_manifest_path=ctx.get("pilot_manifest_path"),
            device=ctx["device"],
            pool_n=len(s1["manifest_df"]),
        )
    else:
        pilot_res = {"status": "not_applicable_non_gtsrb", "dataset": dataset}

    outer_folds = int(p_cfg["outer_folds"])
    primary_seed = int(p_cfg["primary_seed"])
    active_seeds = [int(s) for s in p_cfg.get("active_train_seeds", [primary_seed])]

    # 1) Run primary seed first and verify seed-17 regression (GTSRB only) before training additional seeds.
    if primary_seed in active_seeds:
        _run_seed_folds(out_dir, primary_seed, outer_folds, lock_sha, ctx["device"])
        if dataset == "gtsrb":
            reg_check = verify_seed17_regression(
                out_dir, primary_seed=primary_seed, budget=float(p_cfg["defer_budget"]), outer_folds=outer_folds
            )
            if ctx.get("enforce_seed17_regression") and not reg_check["matches_reference"]:
                raise RuntimeError(
                    f"Seed-{primary_seed} regression check failed before launching additional seeds: {reg_check}"
                )
        else:
            reg_check = {"applicable": False, "dataset": dataset, "matches_reference": True}
    else:
        reg_check = None

    # 2) Run additional training seeds on the exact same locked manifest; benchmark 1st extra seed for 10h budget.
    extra_seeds = [s for s in active_seeds if s != primary_seed]
    extra_seed_durations: dict[int, float] = {}
    first_extra_seed_seconds = None
    projected_total_extra_hours = None
    budget_hours = float(p_cfg.get("budget_hours", 10.0))

    for idx_ex, s_val in enumerate(extra_seeds):
        t_s = time.monotonic()
        _run_seed_folds(out_dir, s_val, outer_folds, lock_sha, ctx["device"])
        dur_s = float(time.monotonic() - t_s)
        extra_seed_durations[s_val] = dur_s
        if idx_ex == 0:
            first_extra_seed_seconds = dur_s
            projected_total_extra_hours = float(dur_s * len(extra_seeds) / 3600.0)
            print(
                f"First extra seed ({s_val}) finished in {dur_s/60.0:.2f} min; "
                f"projected {len(extra_seeds)} extra seeds = {projected_total_extra_hours:.2f} h (budget={budget_hours:.1f} h)."
            )

    fold_records = {}
    train_stats_rows = []
    for s_val in active_seeds:
        for f_id in range(outer_folds):
            f_dir = _fold_dir(out_dir, s_val, f_id)
            if _is_fold_complete(f_dir, lock_sha):
                done = json.loads((f_dir / "fold_done.json").read_text(encoding="utf-8"))
                fold_records[(s_val, f_id)] = done
                ts = dict(done.get("train_stats", {}))
                ts["seed"] = int(s_val)
                ts["fold"] = int(f_id)
                ts["device"] = done.get("device")
                ts["reused_checkpoint"] = bool(done.get("reused_checkpoint", False))
                train_stats_rows.append(ts)

    train_stats_df = pd.DataFrame(train_stats_rows)
    if not train_stats_df.empty:
        write_table(train_stats_df, out_dir / "fold_train_stats.csv")

    elapsed_s = float(time.monotonic() - ctx["started_monotonic"])
    total_train_s = float(train_stats_df["train_seconds"].sum()) if ("train_seconds" in train_stats_df.columns and not train_stats_df.empty) else 0.0
    n_pool = len(s1["manifest_df"])
    n_eval_conds = len(p_cfg["eval_conditions_full"])
    n_rq3_policies = 3 + len(p_cfg.get("rq3_online_routers", ["confidence", "margin", "g0", "g1_roi"]))
    eta_info = {
        "run_mode": cfg["run_mode"],
        "n_pool": int(n_pool),
        "active_train_seeds": active_seeds,
        "elapsed_stage2_s": elapsed_s,
        "observed_fold_train_s_sum": total_train_s,
        "first_extra_seed_seconds": first_extra_seed_seconds,
        "extra_seed_durations_s": {str(k): v for k, v in extra_seed_durations.items()},
        "projected_extra_seeds_hours": projected_total_extra_hours,
        "within_10h_budget": (None if projected_total_extra_hours is None else bool(projected_total_extra_hours < budget_hours)),
        "observed_mean_seconds_per_epoch": float(train_stats_df["seconds_per_epoch"].mean()) if ("seconds_per_epoch" in train_stats_df.columns and not train_stats_df.empty) else 0.0,
        "peak_vram_mb_max": float(train_stats_df["peak_vram_mb"].max()) if ("peak_vram_mb" in train_stats_df.columns and not train_stats_df.empty) else 0.0,
        "full_online_replay_cells": int(n_pool * len(p_cfg["eval_conditions"]) * n_rq3_policies),
        "full_eval_conditions_count": int(n_eval_conds),
        "budget_hours": budget_hours,
    }
    save_json(out_dir / "eta_estimate.json", _to_builtin(eta_info))

    return {
        "pilot_status": pilot_res,
        "seed17_regression": reg_check,
        "fold_records": fold_records,
        "train_stats_df": train_stats_df,
        "eta_info": eta_info,
    }


def stage3_fit_routers_and_rq1(ctx: dict, s1: dict, s2: dict) -> dict:
    """Stage 3: pool OOF logs across seeds, verify invariants, run RQ1 + ROI stratification + interactions."""
    del s1, s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    lock_sha = json.loads((out_dir / "protocol_lock.json").read_text(encoding="utf-8"))["protocol_lock_sha"]
    outer_folds = int(p_cfg["outer_folds"])
    primary_seed = int(p_cfg["primary_seed"])
    active_seeds = [int(s) for s in p_cfg.get("active_train_seeds", [primary_seed])]

    oof_parts, cal_parts, fit_parts, alpha_parts = [], [], [], []
    completed_seed_folds = []
    completed_folds_primary = []

    for s_val in active_seeds:
        for f_id in range(outer_folds):
            f_dir = _fold_dir(out_dir, s_val, f_id)
            if not _is_fold_complete(f_dir, lock_sha):
                continue
            completed_seed_folds.append((s_val, f_id))
            if s_val == primary_seed:
                completed_folds_primary.append(f_id)
            oof_parts.append(pd.read_parquet(f_dir / "oof_tracks.parquet"))
            cal_parts.append(pd.read_parquet(f_dir / "cal_tracks.parquet"))
            fit_parts.append(pd.read_parquet(f_dir / "dev_fit_tracks.parquet"))
            alpha_parts.append(pd.read_csv(f_dir / "fold_alpha_selection.csv"))

    if not oof_parts:
        raise RuntimeError("No completed (seed, fold) outputs found to aggregate in Stage 3")

    oof_all_df = pd.concat(oof_parts, ignore_index=True)
    cal_all_df = pd.concat(cal_parts, ignore_index=True)
    dev_fit_all_df = pd.concat(fit_parts, ignore_index=True)
    alpha_all_df = pd.concat(alpha_parts, ignore_index=True)

    # Save multi-seed per-track logs BEFORE computing any summary tables.
    write_table(oof_all_df, out_dir / "oof_tracks_all_seeds.parquet")
    write_table(cal_all_df, out_dir / "cal_tracks_all_seeds.parquet")
    write_table(dev_fit_all_df, out_dir / "dev_fit_tracks_all_seeds.parquet")
    write_table(alpha_all_df, out_dir / "alpha_selection_all_seeds.csv")

    # Backward-compatible primary-seed slices.
    oof_df = oof_all_df[oof_all_df["seed"] == primary_seed].copy() if (oof_all_df["seed"] == primary_seed).any() else oof_all_df.copy()
    cal_df = cal_all_df[cal_all_df["seed"] == primary_seed].copy() if (cal_all_df["seed"] == primary_seed).any() else cal_all_df.copy()
    alpha_df = alpha_all_df[alpha_all_df["seed"] == primary_seed].copy() if (alpha_all_df["seed"] == primary_seed).any() else alpha_all_df.copy()

    write_table(oof_df, out_dir / "oof_tracks.parquet")
    write_table(cal_df, out_dir / "cal_tracks.parquet")
    write_table(alpha_df, out_dir / "alpha_selection.csv")

    clean_oof = oof_df[oof_df["condition"] == "clean_clean"].copy()
    fixed_clean_10 = evaluate_proposal_fixed_budget(
        clean_oof,
        budgets=(float(p_cfg["defer_budget"]),),
        router_keys=PROPOSAL_ALL_ROUTERS,
        group_col="fold",
    )
    write_table(fixed_clean_10, out_dir / "rq1_clean_by_fold.csv")

    clean_sens_df = evaluate_proposal_fixed_budget(
        clean_oof,
        budgets=tuple(float(b) for b in p_cfg["clean_sensitivity_budgets"]),
        router_keys=("confidence", "margin", "max_logit_norm", "g0", "g1_roi", "ridge_crop", "ridge_roi_only"),
        group_col="fold",
    )
    write_table(clean_sens_df, out_dir / "appendix_sensitivity_budgets.csv")

    shift_routers = tuple(p_cfg.get("rq1_shift_routers", ["confidence", "margin", "g0", "g1_roi"]))
    shift_df = evaluate_proposal_fixed_budget(
        oof_df,
        budgets=(float(p_cfg["defer_budget"]),),
        router_keys=shift_routers,
        group_col="fold",
    )
    write_table(shift_df, out_dir / "appendix_robustness_shift.csv")

    pair_breakdowns = [
        compare_router_pair_fixed_budget(clean_oof, "g1_roi", "margin", budget=float(p_cfg["defer_budget"]), condition="clean_clean", group_col="fold"),
        compare_router_pair_fixed_budget(clean_oof, "g1_roi", "g0", budget=float(p_cfg["defer_budget"]), condition="clean_clean", group_col="fold"),
        compare_router_pair_fixed_budget(clean_oof, "g1_roi", "confidence", budget=float(p_cfg["defer_budget"]), condition="clean_clean", group_col="fold"),
        compare_router_pair_fixed_budget(clean_oof, "ridge_crop", "margin", budget=float(p_cfg["defer_budget"]), condition="clean_clean", group_col="fold"),
        compare_router_pair_fixed_budget(clean_oof, "ridge_crop", "g0", budget=float(p_cfg["defer_budget"]), condition="clean_clean", group_col="fold"),
    ]
    breakdown_df = pd.DataFrame([{k: v for k, v in rec.items() if k != "per_fold"} for rec in pair_breakdowns])
    write_table(breakdown_df, out_dir / "rq1_error_breakdown.csv")

    fold_contrasts_df = build_rq1_fold_contrasts(
        fixed_clean_10,
        budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        group_col="fold",
    )
    write_table(fold_contrasts_df, out_dir / "rq1_fold_contrasts.csv")

    roi_vs_conf_pair = next(
        rec for rec in pair_breakdowns if rec["router_a"] == "g1_roi" and rec["router_b"] == "confidence"
    )
    roi_vs_conf_overlap_df = build_router_pair_overlap_table(roi_vs_conf_pair, group_col="fold")
    write_table(roi_vs_conf_overlap_df, out_dir / "rq1_roi_vs_confidence_overlap.csv")

    table5_display_df = format_table5_overlap_display(roi_vs_conf_overlap_df, group_col="fold")
    write_table(table5_display_df, out_dir / "rq1_table5_overlap_display.csv")

    budget_sens_contrasts_df = build_budget_sensitivity_contrasts(
        clean_sens_df,
        budgets=tuple(float(b) for b in p_cfg["clean_sensitivity_budgets"]),
        primary_budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        group_col="fold",
    )
    write_table(budget_sens_contrasts_df, out_dir / "rq1_budget_sensitivity_contrasts.csv")

    # Multi-seed fixed-budget evaluation + contrasts + exploratory ROI stratification & interactions.
    multiseed_fixed_df = evaluate_multiseed_fixed_budget(
        oof_all_df[oof_all_df["condition"] == "clean_clean"],
        budgets=(float(p_cfg["defer_budget"]),),
        router_keys=PROPOSAL_ALL_ROUTERS,
        group_col="fold",
    )
    multiseed_by_seed_df, multiseed_contrasts_df = build_multiseed_contrasts(
        multiseed_fixed_df,
        budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        group_col="fold",
    )
    write_table(multiseed_by_seed_df, out_dir / "rq1_multiseed_by_seed_fold.csv")
    write_table(multiseed_contrasts_df, out_dir / "rq1_multiseed_contrasts.csv")

    # Per-router cross-seed clean accuracy summary.
    ms_acc_rows = []
    for r_key, r_grp in multiseed_fixed_df.groupby("router", sort=False):
        per_seed = []
        for s_val, s_grp in r_grp.groupby("seed", sort=True):
            n_tot = int(s_grp["n_tracks"].sum())
            acc_s = 100.0 * float((s_grp["accuracy"] * s_grp["n_tracks"]).sum()) / float(n_tot)
            net_s = float(s_grp["net_correct_gain"].sum())
            per_seed.append((int(s_val), acc_s, net_s))
        accs = [p[1] for p in per_seed]
        nets = [p[2] for p in per_seed]
        ms_acc_rows.append({
            "router": str(r_key),
            "label": str(r_grp["label"].iloc[0]),
            "n_tracks_per_seed": int(r_grp[r_grp["seed"] == per_seed[0][0]]["n_tracks"].sum()),
            "n_seeds": int(len(per_seed)),
            "mean_acc_pct": float(np.mean(accs)),
            "sd_acc_pct": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "min_acc_pct": float(np.min(accs)),
            "max_acc_pct": float(np.max(accs)),
            "mean_net_gain": float(np.mean(nets)),
            "sd_net_gain": float(np.std(nets, ddof=1)) if len(nets) > 1 else 0.0,
        })
    multiseed_acc_df = pd.DataFrame(ms_acc_rows)
    write_table(multiseed_acc_df, out_dir / "rq1_multiseed_clean_accuracy.csv")

    interaction_df = multiseed_contrasts_df[
        multiseed_contrasts_df["comparison"].isin([
            "g1_roi_vs_g0",
            "ridge_crop_vs_g0",
            "g1_roi_interact_vs_g0",
            "g1_roi_interact_vs_g1_roi",
            "ridge_crop_interact_vs_g0",
            "ridge_crop_interact_vs_ridge_crop",
        ])
    ].reset_index(drop=True)
    write_table(interaction_df, out_dir / "rq1_roi_interaction_contrasts.csv")

    roi_strat_by_seed_df, roi_strat_summary_df, roi_thresh_df = evaluate_roi_size_stratification(
        dev_fit_all_df,
        oof_all_df,
        budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        routers=("g0", "g1_roi", "margin", "confidence", "ridge_crop", "g1_roi_interact", "ridge_crop_interact"),
        size_col="log_roi_area",
        group_col="fold",
    )
    write_table(roi_strat_by_seed_df, out_dir / "rq1_roi_size_stratification_by_seed.csv")
    write_table(roi_strat_summary_df, out_dir / "rq1_roi_size_stratification_summary.csv")
    write_table(roi_thresh_df, out_dir / "roi_size_tertile_thresholds.csv")

    crop_strat_by_seed_df, crop_strat_summary_df, _ = evaluate_roi_size_stratification(
        dev_fit_all_df,
        oof_all_df,
        budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        routers=("g0", "g1_roi", "ridge_crop", "g1_roi_interact", "ridge_crop_interact"),
        size_col="log_crop_area",
        group_col="fold",
    )
    del crop_strat_by_seed_df
    write_table(crop_strat_summary_df, out_dir / "rq1_crop_size_stratification_summary.csv")

    has_lighting = "lighting_condition" in oof_all_df.columns and oof_all_df["lighting_condition"].nunique() >= 2
    if has_lighting:
        lighting_by_seed_df, lighting_summary_df = evaluate_lighting_subgroups(
            oof_all_df,
            budget=float(p_cfg["defer_budget"]),
            condition="clean_clean",
            group_col="fold",
        )
        day_to_night_df = evaluate_day_to_night_transfer(
            dev_fit_all_df,
            cal_all_df,
            oof_all_df,
            cfg,
            budget=float(p_cfg["defer_budget"]),
            condition="clean_clean",
            group_col="fold",
        )
        write_table(lighting_by_seed_df, out_dir / "rq1_lighting_subgroup_by_seed.csv")
        write_table(lighting_summary_df, out_dir / "rq1_lighting_subgroup_summary.csv")
        write_table(day_to_night_df, out_dir / "rq1_day_to_night_shift.csv")
    else:
        lighting_by_seed_df = pd.DataFrame()
        lighting_summary_df = pd.DataFrame()
        day_to_night_df = pd.DataFrame()

    inv_res = None
    for s_val in sorted(int(s) for s in oof_all_df["seed"].unique()):
        inv_s = verify_proposal_invariants(
            oof_all_df[oof_all_df["seed"] == s_val],
            router_keys=PROPOSAL_ALL_ROUTERS,
            budget=float(p_cfg["defer_budget"]),
            condition_pairs=[tuple(p) for p in p_cfg["rq2_pairs"]],
            group_col="fold",
            rng_seed=int(p_cfg["primary_seed"]),
        )
        if s_val == primary_seed or inv_res is None:
            inv_res = inv_s

    return {
        "completed_folds": completed_folds_primary,
        "completed_seed_folds": completed_seed_folds,
        "oof_df": oof_df,
        "oof_all_df": oof_all_df,
        "cal_df": cal_df,
        "cal_all_df": cal_all_df,
        "dev_fit_all_df": dev_fit_all_df,
        "clean_oof": clean_oof,
        "fixed_clean_10": fixed_clean_10,
        "clean_sens_df": clean_sens_df,
        "shift_df": shift_df,
        "breakdown_df": breakdown_df,
        "pair_breakdowns": pair_breakdowns,
        "fold_contrasts_df": fold_contrasts_df,
        "roi_vs_conf_overlap_df": roi_vs_conf_overlap_df,
        "table5_display_df": table5_display_df,
        "budget_sens_contrasts_df": budget_sens_contrasts_df,
        "multiseed_by_seed_df": multiseed_by_seed_df,
        "multiseed_contrasts_df": multiseed_contrasts_df,
        "multiseed_acc_df": multiseed_acc_df,
        "interaction_df": interaction_df,
        "roi_strat_by_seed_df": roi_strat_by_seed_df,
        "roi_strat_summary_df": roi_strat_summary_df,
        "roi_thresh_df": roi_thresh_df,
        "crop_strat_summary_df": crop_strat_summary_df,
        "lighting_by_seed_df": lighting_by_seed_df,
        "lighting_summary_df": lighting_summary_df,
        "day_to_night_df": day_to_night_df,
        "invariants": inv_res,
    }


def stage4_rq2_bootstrap_and_rq3_online(ctx: dict, s1: dict, s2: dict, s3: dict) -> dict:
    """Stage 4: RQ2 Dual-Oracle, shared-track multi-seed bootstrap, power, and RQ3 online replay."""
    del s1, s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    oof_df = s3["oof_df"]
    oof_all_df = s3.get("oof_all_df", oof_df)
    cal_all_df = s3.get("cal_all_df", s3.get("cal_df", pd.DataFrame()))
    present_conds = set(oof_df["condition"].astype(str))
    bootstrap_seed = int(p_cfg.get("bootstrap_seed", p_cfg["primary_seed"]))
    primary_seed = int(p_cfg["primary_seed"])

    # 1. RQ2 Dual-Oracle + bootstrap (on primary seed F0-matched condition pairs).
    valid_pairs = [tuple(p) for p in p_cfg["rq2_pairs"] if p[0] in present_conds and p[1] in present_conds]
    rq2_routers = tuple(p_cfg.get("rq1_shift_routers", ["confidence", "margin", "g0", "g1_roi"]))
    if valid_pairs:
        rq2_df, rq2_by_fold_df = evaluate_rq2_dual_oracle(
            oof_df,
            condition_pairs=valid_pairs,
            router_keys=rq2_routers,
            budget=float(p_cfg["defer_budget"]),
            group_col="fold",
        )
        rq2_boot_df = paired_rq2_oracle_bootstrap(
            oof_df,
            condition_pairs=valid_pairs,
            routers=rq2_routers,
            budget=float(p_cfg["defer_budget"]),
            n_bootstrap=int(p_cfg["bootstrap_samples"]),
            bootstrap_seed=bootstrap_seed,
            group_col="fold",
        )
    else:
        rq2_df = pd.DataFrame()
        rq2_by_fold_df = pd.DataFrame()
        rq2_boot_df = pd.DataFrame()
    write_table(rq2_df, out_dir / "rq2_dual_oracle.csv")
    write_table(rq2_by_fold_df, out_dir / "rq2_dual_oracle_by_fold.csv")
    write_table(rq2_boot_df, out_dir / "rq2_dual_oracle_bootstrap.csv")

    # 2. Paired OOF bootstrap on clean_clean@10% (primary H1 + secondary + separate exploratory_interaction family).
    contrasts = [
        ("g1_roi", "margin", "Ridge + ROI − Margin (Chính H1)", "primary"),
        ("g1_roi", "g0", "Ridge + ROI − Ridge xác suất (Giá trị ROI)", "secondary_clean"),
        ("ridge_crop", "margin", "Ridge + crop − Margin", "secondary_clean"),
        ("ridge_crop", "g0", "Ridge + crop − Ridge xác suất", "secondary_clean"),
        ("g0", "margin", "Ridge xác suất − Margin", "secondary_clean"),
        ("ridge_roi_only", "margin", "Ridge chỉ ROI − Margin", "secondary_clean"),
        ("max_logit_norm", "margin", "Max-logit chuẩn hóa − Margin", "secondary_clean"),
        ("g0", "ridge_no_p", "Ridge xác suất − Bỏ P", "secondary_ablation"),
        ("g0", "ridge_no_m", "Ridge xác suất − Bỏ M", "secondary_ablation"),
        ("g0", "ridge_no_h", "Ridge xác suất − Bỏ H", "secondary_ablation"),
        ("g1_roi_interact", "g0", "Ridge + ROI + ROI×Margin − g0 (Thăm dò)", "exploratory_interaction"),
        ("g1_roi_interact", "g1_roi", "Ridge + ROI + ROI×Margin − g1_roi (Thăm dò)", "exploratory_interaction"),
        ("ridge_crop_interact", "g0", "Ridge + crop + crop×Margin − g0 (Thăm dò)", "exploratory_interaction"),
        ("ridge_crop_interact", "ridge_crop", "Ridge + crop + crop×Margin − Ridge + crop (Thăm dò)", "exploratory_interaction"),
    ]
    boot_df = paired_oof_bootstrap(
        oof_df,
        contrasts=contrasts,
        condition="clean_clean",
        budget=float(p_cfg["defer_budget"]),
        n_bootstrap=int(p_cfg["bootstrap_samples"]),
        bootstrap_seed=bootstrap_seed,
        group_col="fold",
        practical_margin_pp=float(p_cfg.get("practical_margin_pp", 1.0)),
    )
    write_table(boot_df, out_dir / "oof_bootstrap_contrasts.csv")

    # 3. Multi-seed shared-track bootstrap (evaluating exact same N tracks across all seeds).
    multiseed_boot_df = paired_multiseed_oof_bootstrap(
        oof_all_df,
        contrasts=[
            ("g1_roi", "margin", "Ridge + ROI (g1_roi) − Margin (Chính H1)", "primary"),
            ("g1_roi", "g0", "Ridge + ROI (g1_roi) − Ridge xác suất (g0) (Giá trị ROI)", "secondary_clean"),
            ("ridge_crop", "margin", "Ridge + crop − Margin", "secondary_clean"),
            ("ridge_crop", "g0", "Ridge + crop − Ridge xác suất (g0)", "secondary_clean"),
            ("g0", "margin", "Ridge xác suất (g0) − Margin", "secondary_clean"),
            ("g1_roi_interact", "g0", "Ridge + ROI + ROI×Margin − g0 (Thăm dò)", "exploratory_interaction"),
            ("g1_roi_interact", "g1_roi", "Ridge + ROI + ROI×Margin − g1_roi (Thăm dò)", "exploratory_interaction"),
            ("ridge_crop_interact", "g0", "Ridge + crop + crop×Margin − g0 (Thăm dò)", "exploratory_interaction"),
            ("ridge_crop_interact", "ridge_crop", "Ridge + crop + crop×Margin − Ridge + crop (Thăm dò)", "exploratory_interaction"),
        ],
        condition="clean_clean",
        budget=float(p_cfg["defer_budget"]),
        n_bootstrap=int(p_cfg["bootstrap_samples"]),
        bootstrap_seed=bootstrap_seed,
        group_col="fold",
        practical_margin_pp=float(p_cfg.get("practical_margin_pp", 1.0)),
    )
    write_table(multiseed_boot_df, out_dir / "rq1_multiseed_bootstrap_contrasts.csv")

    # 4. Paired correctness-disagreement power & sample-size simulation.
    power_df = compute_paired_disagreement_power(
        oof_all_df,
        contrasts=[
            ("g1_roi", "margin", "Ridge + ROI − Margin (Chính H1)", "primary"),
            ("g1_roi", "g0", "Ridge + ROI − Ridge xác suất (Giá trị ROI)", "secondary_clean"),
        ],
        condition="clean_clean",
        budget=float(p_cfg["defer_budget"]),
        target_pp=float(p_cfg.get("power_target_pp", 1.0)),
        n_sim=int(p_cfg.get("power_sim_draws", 400)),
        sim_seed=bootstrap_seed,
        group_col="fold",
    )
    write_table(power_df, out_dir / "rq1_paired_disagreement_power.csv")

    # 5. RQ3 online replay on a single idle device (scoped by default to seed 17, processing time only).
    data_root = Path(ctx["data_root"])
    online_device = torch.device("cuda:0" if ctx["device"].type == "cuda" else "cpu")
    eval_conds = dict(p_cfg["eval_conditions"])
    rq3_seeds = [int(s) for s in p_cfg.get("rq3_online_seeds", [primary_seed])]
    available_seeds = set(int(s) for s in oof_all_df["seed"].unique())
    rq3_seeds = [s for s in rq3_seeds if s in available_seeds] or [primary_seed]
    online_logs = []
    for s_val in rq3_seeds:
        s_oof = oof_all_df[oof_all_df["seed"] == s_val]
        for f_id in sorted(int(f) for f in s_oof["fold"].unique()):
            f_dir = _fold_dir(out_dir, s_val, f_id)
            part_path = f_dir / "online_tracks.parquet"
            if part_path.is_file():
                online_logs.append(pd.read_parquet(part_path))
                continue

            bundle = ProposalRouterBundle.from_dict(json.loads((f_dir / "fold_routers.json").read_text(encoding="utf-8")))
            rules_raw = json.loads((f_dir / "fold_rules.json").read_text(encoding="utf-8"))
            rules = [Rule(**r) for r in rules_raw]
            state = torch.load(f_dir / "checkpoint.pt", weights_only=True, map_location="cpu")
            model = make_model(cfg, False)
            model.load_state_dict(state["state_dict"], strict=True)
            model = model.to(online_device).eval()
            online = Online(data_root, model, online_device, cfg)

            fold_oof = s_oof[s_oof["fold"] == f_id].reset_index(drop=True)
            fold_part = evaluate(
                online,
                fold_oof,
                eval_conds,
                rules,
                bundle,
                cfg,
                seed=int(s_val) + int(f_id),
                check_time=lambda: None,
            )
            fold_part["fold"] = int(f_id)
            fold_part["seed"] = int(s_val)
            fold_part["latency_source"] = f"measured_online_{online_device}_seed_{s_val}"
            write_table(fold_part, part_path)
            online_logs.append(fold_part)

    online_df = pd.concat(online_logs, ignore_index=True) if online_logs else pd.DataFrame()
    write_table(online_df, out_dir / "online_tracks.parquet")
    rq3_summary_df, rq3_by_fold_df = summarize_rq3_online(online_df, group_col="fold")
    write_table(rq3_summary_df, out_dir / "appendix_rq3_online_cost.csv")
    write_table(rq3_by_fold_df, out_dir / "rq3_online_by_fold.csv")

    online_scope = f"seeds={rq3_seeds}_processing_only_excl_interframe_wait"
    horizon_df = build_rq3_horizon_tradeoff_table(rq3_summary_df, condition="clean_clean", online_timing_scope=online_scope)
    write_table(horizon_df, out_dir / "table_rq3_f0_f15_tradeoff.csv")

    early_curve_df = build_early_exit_tradeoff_curve(
        cal_all_df, oof_all_df, cfg, condition="clean_clean", group_col="fold"
    )
    write_table(early_curve_df, out_dir / "rq3_early_exit_tradeoff_curve.csv")

    has_lighting = "lighting_condition" in oof_all_df.columns and oof_all_df["lighting_condition"].nunique() >= 2
    if has_lighting:
        lighting_boot_df = paired_lighting_bootstrap(
            oof_all_df,
            contrasts=[
                ("g1_roi", "margin", "Ridge + ROI (g1_roi) − Margin (Chính H1)", "primary"),
                ("g1_roi", "g0", "Ridge + ROI (g1_roi) − Ridge xác suất (g0) (Giá trị ROI)", "secondary_clean"),
                ("g0", "margin", "Ridge xác suất (g0) − Margin", "secondary_clean"),
            ],
            condition="clean_clean",
            budget=float(p_cfg["defer_budget"]),
            n_bootstrap=int(p_cfg["bootstrap_samples"]),
            bootstrap_seed=bootstrap_seed,
            group_col="fold",
            practical_margin_pp=float(p_cfg.get("practical_margin_pp", 1.0)),
        )
        rq2_lighting_df, rq2_lighting_comp_df = evaluate_rq2_by_lighting(
            oof_df,
            condition_pairs=valid_pairs or [("clean_clean", "clean_blur")],
            router_keys=rq2_routers,
            budget=float(p_cfg["defer_budget"]),
            group_col="fold",
        )
        rq3_lighting_df, rq3_lighting_horizon_df = summarize_rq3_by_lighting(
            online_df, condition="clean_clean", group_col="fold"
        )
        write_table(lighting_boot_df, out_dir / "rq1_lighting_bootstrap_contrasts.csv")
        write_table(rq2_lighting_df, out_dir / "rq2_dual_oracle_by_lighting.csv")
        write_table(rq2_lighting_comp_df, out_dir / "rq2_lighting_oracle_comparison.csv")
        write_table(rq3_lighting_df, out_dir / "rq3_lighting_online_summary.csv")
        write_table(rq3_lighting_horizon_df, out_dir / "table_rq3_lighting_tradeoff.csv")
    else:
        lighting_boot_df = pd.DataFrame()
        rq2_lighting_df = pd.DataFrame()
        rq2_lighting_comp_df = pd.DataFrame()
        rq3_lighting_df = pd.DataFrame()
        rq3_lighting_horizon_df = pd.DataFrame()

    return {
        "rq2_df": rq2_df,
        "rq2_by_fold_df": rq2_by_fold_df,
        "rq2_boot_df": rq2_boot_df,
        "boot_df": boot_df,
        "multiseed_boot_df": multiseed_boot_df,
        "power_df": power_df,
        "online_df": online_df,
        "rq3_summary_df": rq3_summary_df,
        "rq3_by_fold_df": rq3_by_fold_df,
        "horizon_df": horizon_df,
        "early_curve_df": early_curve_df,
        "lighting_boot_df": lighting_boot_df,
        "rq2_lighting_df": rq2_lighting_df,
        "rq2_lighting_comp_df": rq2_lighting_comp_df,
        "rq3_lighting_df": rq3_lighting_df,
        "rq3_lighting_horizon_df": rq3_lighting_horizon_df,
    }


def stage5_verify_and_export(ctx: dict, s1: dict, s2: dict, s3: dict, s4: dict) -> dict:
    """Stage 5: verify all (seed, fold) pairs complete, export tables, figures, and summary."""
    del s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    outer_folds = int(p_cfg["outer_folds"])
    primary_seed = int(p_cfg["primary_seed"])
    active_seeds = [int(s) for s in p_cfg.get("active_train_seeds", [primary_seed])]
    lock_sha = s1["protocol_lock_sha"]

    missing_seed_folds = [
        {"seed": int(s_val), "fold": int(f_id)}
        for s_val in active_seeds
        for f_id in range(outer_folds)
        if not _is_fold_complete(_fold_dir(out_dir, s_val, f_id), lock_sha)
    ]
    missing_folds_primary = [
        f_id for f_id in range(outer_folds)
        if not _is_fold_complete(_fold_dir(out_dir, primary_seed, f_id), lock_sha)
    ]
    if missing_seed_folds:
        status = {
            "complete": False,
            "missing_folds": missing_folds_primary,
            "missing_seed_folds": missing_seed_folds,
            "completed_folds": [f for f in range(outer_folds) if f not in missing_folds_primary],
            "message": f"Chưa hoàn tất đủ {len(active_seeds)}×{outer_folds} (seed, fold) (thiếu {missing_seed_folds}). Chạy lại để resume.",
        }
        save_json(out_dir / "status.json", status)
        return status

    dataset = str(cfg.get("dataset", p_cfg.get("dataset", "gtsrb"))).lower()
    dataset_label = str(p_cfg.get("dataset_display_name", "GTSRB"))

    table1_df = build_proposal_table1_data_split(
        s1["inventory_summary"],
        s1["manifest_df"],
        s1["rare_exceptions_df"],
        s1["pilot_info"],
        dataset_display_name=dataset_label,
    )
    table2_df = build_proposal_table2_clean_accuracy(
        s3["fixed_clean_10"],
        s4["boot_df"],
        s3["clean_oof"],
        group_col="fold",
    )
    write_table(table1_df, out_dir / "table1_data_split.csv")
    write_table(table2_df, out_dir / "table2_clean_accuracy.csv")

    fig1_path = None
    if not s4["rq2_df"].empty:
        fig1_path = plot_proposal_figure1_dual_oracle(
            s4["rq2_df"], s4["rq2_boot_df"], out_dir / "figure1_dual_oracle_bounds.png"
        )
    fig2_path = None
    if not s4["rq3_summary_df"].empty:
        fig2_path = plot_proposal_figure2_timely_accuracy(
            s4["rq3_summary_df"], out_dir / "figure2_timely_accuracy_cost.png"
        )
    fig_seed_path = None
    if not s3["multiseed_by_seed_df"].empty:
        fig_seed_path = plot_proposal_figure_seed_stability(
            s3["multiseed_by_seed_df"], s4["multiseed_boot_df"], out_dir / "figure_seed_stability_contrasts.png",
            dataset_label=dataset_label,
        )
    fig_curve_path = None
    if not s4["early_curve_df"].empty:
        fig_curve_path = plot_early_exit_tradeoff_curve(
            s4["early_curve_df"], out_dir / "figure_early_exit_tradeoff.png"
        )
    fig_light_path = None
    l_rq1 = s3.get("lighting_summary_df")
    l_rq3 = s4.get("rq3_lighting_df")
    if (l_rq1 is not None and not l_rq1.empty) or (l_rq3 is not None and not l_rq3.empty):
        fig_light_path = plot_lighting_day_vs_night(
            l_rq1 if l_rq1 is not None else pd.DataFrame(),
            l_rq3 if l_rq3 is not None else pd.DataFrame(),
            out_dir / "figure_lighting_day_vs_night.png",
        )

    summary_md = write_proposal_summary(
        out_dir,
        table1_df,
        table2_df,
        s4["rq2_df"],
        s4["rq3_summary_df"],
        s4["boot_df"],
        meta={
            "dataset": dataset,
            "dataset_display_name": dataset_label,
            "num_classes": int(cfg.get("num_classes", 43)),
            "repo_url": p_cfg.get("repo_url", "https://github.com/ToanThinh1208/taimma-voi-defer"),
            "run_mode": cfg["run_mode"],
            "historical_commit_sha": p_cfg["historical_commit_sha"],
            "current_git_sha": ctx["provenance"]["current_git_sha"],
            "manifest_source": s1["inventory_summary"].get("manifest_source", "generated_from_split_seed"),
            "split_seed": int(p_cfg["split_seed"]),
            "primary_seed": int(primary_seed),
            "train_seeds": active_seeds,
            "tie_break_seed": int(p_cfg["tie_break_seed"]),
            "bootstrap_seed": int(p_cfg["bootstrap_seed"]),
            "primary_fusion": str(p_cfg["primary_fusion"]),
            "bootstrap_samples": int(p_cfg["bootstrap_samples"]),
        },
        multiseed_contrasts_df=s3.get("multiseed_contrasts_df"),
        multiseed_boot_df=s4.get("multiseed_boot_df"),
        overlap_display_df=s3.get("table5_display_df"),
        roi_strat_df=s3.get("roi_strat_summary_df"),
        interaction_df=s3.get("interaction_df"),
        horizon_df=s4.get("horizon_df"),
        power_df=s4.get("power_df"),
        lighting_rq1_df=l_rq1,
        lighting_boot_df=s4.get("lighting_boot_df"),
        day_to_night_df=s3.get("day_to_night_df"),
        lighting_oracle_comp_df=s4.get("rq2_lighting_comp_df"),
        lighting_rq3_horizon_df=s4.get("rq3_lighting_horizon_df"),
        has_lighting_figure=bool(fig_light_path),
    )
    status = {
        "complete": True,
        "dataset": dataset,
        "missing_folds": [],
        "missing_seed_folds": [],
        "completed_folds": list(range(outer_folds)),
        "completed_seeds": active_seeds,
        "table1_path": str(out_dir / "table1_data_split.csv"),
        "table2_path": str(out_dir / "table2_clean_accuracy.csv"),
        "figure1_path": str(fig1_path) if fig1_path else None,
        "figure2_path": str(fig2_path) if fig2_path else None,
        "figure_seed_stability_path": str(fig_seed_path) if fig_seed_path else None,
        "figure_early_exit_path": str(fig_curve_path) if fig_curve_path else None,
        "figure_lighting_path": str(fig_light_path) if fig_light_path else None,
        "summary_md_path": str(summary_md),
    }
    save_json(out_dir / "status.json", status)
    return {
        **status,
        "table1_df": table1_df,
        "table2_df": table2_df,
        "summary_md": summary_md,
    }


def _discover_posthoc_out_dir() -> Path | None:
    """Locate an existing proposal output directory containing saved OOF artifacts."""
    candidates: list[Path] = []
    for env_name in ("VOI_POSTHOC_DIR", "VOI_PROPOSAL_OUT"):
        val = _clean_env_path(env_name)
        if val:
            candidates.append(Path(val).resolve())
    candidates.extend([
        Path("/kaggle/working/results_proposal"),
        Path("results_proposal").resolve(),
    ])
    for cand in candidates:
        if (cand / "oof_tracks.parquet").is_file() or (cand / "rq1_clean_by_fold.csv").is_file():
            return cand

    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        parquet_dirs = [p.parent for p in sorted(kaggle_in.rglob("oof_tracks.parquet"))]
        for d in parquet_dirs:
            if (d / "rq1_clean_by_fold.csv").is_file():
                return d
        if parquet_dirs:
            return parquet_dirs[0]

    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _resolve_posthoc_save_dir(resolved_out_dir: Path | None, save_dir=None) -> Path:
    """Resolve a writable output directory for post-hoc RQ1 CSV files."""
    if save_dir is not None:
        return Path(save_dir).resolve()
    if resolved_out_dir is not None:
        is_kaggle_input = resolved_out_dir.as_posix().startswith("/kaggle/input")
        if not is_kaggle_input:
            return resolved_out_dir
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/results_proposal_posthoc")
    return Path("results_proposal_posthoc").resolve()


def run_posthoc_rq1_analysis(
    out_dir=None,
    save_dir=None,
    fixed_clean_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    sens_df: pd.DataFrame | None = None,
    budget: float = 0.10,
    sensitivity_budgets=(0.05, 0.10, 0.25),
    condition: str = "clean_clean",
    group_col: str = "fold",
    seed: int | None = None,
    save_outputs: bool = True,
) -> dict:
    """Run CPU post-hoc RQ1 fold-contrast, ROI-vs-Confidence overlap, and budget sensitivity tables.

    Supports three input modes:
    1. In-memory DataFrames from an active Stage 3 kernel (fixed_clean_df, oof_df, sens_df).
    2. Saved Stage 3 outputs on disk (rq1_clean_by_fold.csv, oof_tracks.parquet, appendix_sensitivity_budgets.csv).
    3. Parquet-only fallback reconstructing rq1_clean_by_fold and sensitivity tables from oof_tracks.parquet.
    """
    resolved_out_dir = Path(out_dir).resolve() if out_dir is not None else _discover_posthoc_out_dir()
    resolved_save_dir = _resolve_posthoc_save_dir(resolved_out_dir, save_dir=save_dir)
    sources: dict[str, str] = {}

    if oof_df is not None:
        oof_loaded = oof_df.copy()
        sources["oof_df"] = "in_memory"
    elif resolved_out_dir is not None and (resolved_out_dir / "oof_tracks.parquet").is_file():
        oof_path = resolved_out_dir / "oof_tracks.parquet"
        oof_loaded = pd.read_parquet(oof_path)
        sources["oof_df"] = str(oof_path)
    else:
        raise FileNotFoundError(
            "oof_tracks.parquet is required to recover exact per-fold top-k selections and ROI vs Confidence "
            "overlap counts (a saved .ipynb output alone does not preserve per-track selection masks)."
        )

    if "seed" in oof_loaded.columns and oof_loaded["seed"].nunique() > 1:
        target_seed = 17 if seed is None else int(seed)
        if target_seed not in set(int(s) for s in oof_loaded["seed"].unique()):
            target_seed = int(sorted(oof_loaded["seed"].unique())[0])
        oof_loaded = oof_loaded[oof_loaded["seed"] == target_seed].copy()

    clean_oof = oof_loaded[oof_loaded["condition"].astype(str) == str(condition)].copy()
    if clean_oof.empty:
        raise ValueError(f"No rows found in oof_df for condition={condition!r}")

    if fixed_clean_df is not None:
        fixed_loaded = fixed_clean_df.copy()
        sources["fixed_clean_df"] = "in_memory"
    elif resolved_out_dir is not None and (resolved_out_dir / "rq1_clean_by_fold.csv").is_file():
        fc_path = resolved_out_dir / "rq1_clean_by_fold.csv"
        fixed_loaded = pd.read_csv(fc_path)
        sources["fixed_clean_df"] = str(fc_path)
    else:
        fixed_loaded = evaluate_proposal_fixed_budget(
            clean_oof,
            budgets=(float(budget),),
            router_keys=PROPOSAL_ALL_ROUTERS,
            group_col=group_col,
        )
        sources["fixed_clean_df"] = "reconstructed_from_oof_parquet"

    if sens_df is not None:
        sens_loaded = sens_df.copy()
        sources["sens_df"] = "in_memory"
    elif resolved_out_dir is not None and (resolved_out_dir / "appendix_sensitivity_budgets.csv").is_file():
        sens_path = resolved_out_dir / "appendix_sensitivity_budgets.csv"
        sens_loaded = pd.read_csv(sens_path)
        sources["sens_df"] = str(sens_path)
    else:
        sens_loaded = evaluate_proposal_fixed_budget(
            clean_oof,
            budgets=tuple(float(b) for b in sensitivity_budgets),
            router_keys=("confidence", "margin", "max_logit_norm", "g0", "g1_roi", "ridge_crop", "ridge_roi_only"),
            group_col=group_col,
        )
        sources["sens_df"] = "reconstructed_from_oof_parquet"

    fold_contrasts_df = build_rq1_fold_contrasts(
        fixed_loaded,
        budget=float(budget),
        condition=condition,
        group_col=group_col,
    )
    pair_roi_vs_conf = compare_router_pair_fixed_budget(
        oof_loaded,
        router_a="g1_roi",
        router_b="confidence",
        budget=float(budget),
        condition=condition,
        group_col=group_col,
    )
    roi_vs_conf_overlap_df = build_router_pair_overlap_table(pair_roi_vs_conf, group_col=group_col)
    table5_display_df = format_table5_overlap_display(roi_vs_conf_overlap_df, group_col=group_col)
    budget_sens_contrasts_df = build_budget_sensitivity_contrasts(
        sens_loaded,
        budgets=tuple(float(b) for b in sensitivity_budgets),
        primary_budget=float(budget),
        condition=condition,
        group_col=group_col,
    )

    # Unconditional mathematical invariants across the generated tables.
    fc_folds = fold_contrasts_df[fold_contrasts_df[group_col] != "pooled"]
    fc_pooled = fold_contrasts_df[fold_contrasts_df[group_col] == "pooled"].iloc[0]
    for col in (
        "n_tracks",
        "k",
        "margin_net_gain",
        "confidence_net_gain",
        "g0_net_gain",
        "g1_roi_net_gain",
        "roi_minus_margin_net_gain",
        "roi_minus_g0_net_gain",
    ):
        fold_sum = float(fc_folds[col].sum())
        pool_val = float(fc_pooled[col])
        if abs(fold_sum - pool_val) > 1e-9:
            raise AssertionError(f"Fold sum mismatch for {col}: {fold_sum} != {pool_val}")

    ov_folds = roi_vs_conf_overlap_df[roi_vs_conf_overlap_df[group_col] != "pooled"]
    ov_pooled = roi_vs_conf_overlap_df[roi_vs_conf_overlap_df[group_col] == "pooled"].iloc[0]
    for row in ov_folds.itertuples(index=False):
        if int(row.only_a_selected) != int(row.only_b_selected):
            raise AssertionError(f"only_a_selected != only_b_selected in fold={getattr(row, group_col)}")
        if int(row.both_selected) + int(row.only_a_selected) != int(row.k):
            raise AssertionError(f"both_selected + only_a_selected != k in fold={getattr(row, group_col)}")

    fixed_sub = fixed_loaded.copy()
    if "condition" in fixed_sub.columns:
        fixed_sub = fixed_sub[fixed_sub["condition"].astype(str) == str(condition)]
    if "budget" in fixed_sub.columns:
        fixed_sub = fixed_sub[np.isclose(fixed_sub["budget"].astype(float), float(budget), atol=1e-9)]
    roi_rows = fixed_sub[fixed_sub["router"].astype(str) == "g1_roi"]
    conf_rows = fixed_sub[fixed_sub["router"].astype(str) == "confidence"]

    roi_fixed_total = float(roi_rows["fixed_errors"].sum())
    roi_intro_total = float(roi_rows["introduced_errors"].sum())
    roi_net_total = float(roi_rows["net_correct_gain"].sum())
    conf_fixed_total = float(conf_rows["fixed_errors"].sum())
    conf_intro_total = float(conf_rows["introduced_errors"].sum())
    conf_net_total = float(conf_rows["net_correct_gain"].sum())

    ov_fixed_diff = int(ov_pooled["only_a_fixed"]) - int(ov_pooled["only_b_fixed"])
    ov_intro_diff = int(ov_pooled["only_a_introduced"]) - int(ov_pooled["only_b_introduced"])
    ov_net_diff = int(ov_pooled["net_gain_diff"])

    if abs(ov_fixed_diff - (roi_fixed_total - conf_fixed_total)) > 1e-6:
        raise AssertionError(
            f"Exclusive fixed diff {ov_fixed_diff} != total fixed diff {roi_fixed_total - conf_fixed_total}"
        )
    if abs(ov_intro_diff - (roi_intro_total - conf_intro_total)) > 1e-6:
        raise AssertionError(
            f"Exclusive introduced diff {ov_intro_diff} != total introduced diff {roi_intro_total - conf_intro_total}"
        )
    if abs(ov_net_diff - (roi_net_total - conf_net_total)) > 1e-6:
        raise AssertionError(f"Exclusive net gain diff {ov_net_diff} != total net diff {roi_net_total - conf_net_total}")

    k_by_fold = [int(v) for v in fc_folds["k"].tolist()]
    n_tracks_by_fold = [int(v) for v in fc_folds["n_tracks"].tolist()]
    roi_minus_margin_val = _clean_int_or_float(fc_pooled["roi_minus_margin_net_gain"])
    roi_minus_g0_val = _clean_int_or_float(fc_pooled["roi_minus_g0_net_gain"])

    checks = {
        "k_by_fold": k_by_fold,
        "n_tracks_by_fold": n_tracks_by_fold,
        "total_n_tracks": int(fc_pooled["n_tracks"]),
        "total_k": int(fc_pooled["k"]),
        "pooled_roi_minus_margin_net_gain": roi_minus_margin_val,
        "pooled_roi_minus_g0_net_gain": roi_minus_g0_val,
        "pooled_roi_fixed": _clean_int_or_float(roi_fixed_total),
        "pooled_roi_introduced": _clean_int_or_float(roi_intro_total),
        "pooled_conf_fixed": _clean_int_or_float(conf_fixed_total),
        "pooled_conf_introduced": _clean_int_or_float(conf_intro_total),
        "pooled_overlap_both_selected": int(ov_pooled["both_selected"]),
        "pooled_overlap_only_one_side": int(ov_pooled["only_a_selected"]),
        "pooled_overlap_fixed_diff": int(ov_fixed_diff),
        "pooled_overlap_intro_diff": int(ov_intro_diff),
        "pooled_overlap_net_gain_diff": int(ov_net_diff),
        "all_invariants_passed": True,
        "matches_seed17_reference_run": bool(
            k_by_fold == [35, 35, 35]
            and int(fc_pooled["n_tracks"]) == 1046
            and roi_minus_margin_val == -7
            and roi_minus_g0_val == 2
            and int(ov_pooled["both_selected"]) == 83
            and int(ov_pooled["only_a_selected"]) == 22
            and ov_fixed_diff == 1
            and ov_intro_diff == 1
            and ov_net_diff == 0
        ),
    }

    output_paths: dict[str, str] = {}
    if save_outputs:
        resolved_save_dir.mkdir(parents=True, exist_ok=True)
        p_fc = resolved_save_dir / "rq1_fold_contrasts.csv"
        p_ov = resolved_save_dir / "rq1_roi_vs_confidence_overlap.csv"
        p_t5 = resolved_save_dir / "rq1_table5_overlap_display.csv"
        p_sens = resolved_save_dir / "rq1_budget_sensitivity_contrasts.csv"
        write_table(fold_contrasts_df, p_fc)
        write_table(roi_vs_conf_overlap_df, p_ov)
        write_table(table5_display_df, p_t5)
        write_table(budget_sens_contrasts_df, p_sens)
        output_paths = {
            "rq1_fold_contrasts": str(p_fc),
            "rq1_roi_vs_confidence_overlap": str(p_ov),
            "rq1_table5_overlap_display": str(p_t5),
            "rq1_budget_sensitivity_contrasts": str(p_sens),
        }

    return {
        "fold_contrasts_df": fold_contrasts_df,
        "roi_vs_conf_overlap_df": roi_vs_conf_overlap_df,
        "table5_display_df": table5_display_df,
        "budget_sens_contrasts_df": budget_sens_contrasts_df,
        "pair_roi_vs_conf": pair_roi_vs_conf,
        "checks": checks,
        "sources": sources,
        "out_dir": str(resolved_out_dir) if resolved_out_dir is not None else None,
        "save_dir": str(resolved_save_dir),
        "output_paths": output_paths,
    }


def run_proposal_all(
    data_path=None,
    out_dir=None,
    config_path=REPO / "configs/gtsrb.yaml",
    run_mode: str = "smoke_test",
    smoke_data_mode: str = "synthetic",
    old_results_dir=None,
    pilot_manifest_path=None,
    pilot_ids_sha: str | None = None,
    allow_unverified_pilot: bool = False,
    reconstruct_pilot_from_legacy_seed: bool = False,
    device_str: str | None = None,
    train_seeds: list[int] | None = None,
    locked_manifest_path=None,
    reuse_seed17_dir=None,
    enforce_seed17_regression: bool | None = None,
) -> dict:
    """Execute the full 6-stage proposal pipeline end-to-end."""
    ctx = stage0_setup_and_provenance(
        run_mode=run_mode,
        data_path=data_path,
        out_dir=out_dir,
        config_path=config_path,
        smoke_data_mode=smoke_data_mode,
        old_results_dir=old_results_dir,
        pilot_manifest_path=pilot_manifest_path,
        pilot_ids_sha=pilot_ids_sha,
        allow_unverified_pilot=allow_unverified_pilot,
        reconstruct_pilot_from_legacy_seed=reconstruct_pilot_from_legacy_seed,
        device_str=device_str,
        train_seeds=train_seeds,
        locked_manifest_path=locked_manifest_path,
        reuse_seed17_dir=reuse_seed17_dir,
        enforce_seed17_regression=enforce_seed17_regression,
    )
    s1 = stage1_inventory_pilot_and_lock(ctx)
    s2 = stage2_pilot_replay_and_train_folds(ctx, s1)
    s3 = stage3_fit_routers_and_rq1(ctx, s1, s2)
    s4 = stage4_rq2_bootstrap_and_rq3_online(ctx, s1, s2, s3)
    s5 = stage5_verify_and_export(ctx, s1, s2, s3, s4)
    return {"ctx": ctx, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}


def _main():
    parser = argparse.ArgumentParser(description="TAIMMA GTSRB proposal fold worker / runner")
    parser.add_argument("--worker-fold", type=int, default=None)
    parser.add_argument("--worker-seed", type=int, default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.worker_fold is not None:
        if not args.work_dir:
            raise ValueError("--work-dir is required with --worker-fold")
        run_fold_worker(Path(args.work_dir), int(args.worker_fold), str(args.device), seed=args.worker_seed)


if __name__ == "__main__":
    _main()
