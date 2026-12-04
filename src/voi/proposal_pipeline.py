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
    dataset_root,
    digest,
    file_hash,
    identify_pilot_tracks,
    inventory_tracks,
    manifest as legacy_manifest,
    read_manifest_csv,
    roi_crop_correlation,
    scan_tracks_pre_dedup,
)
from .fixed_budget import (
    _clean_int_or_float,
    budget_k,
    build_budget_sensitivity_contrasts,
    build_router_pair_overlap_table,
    build_rq1_fold_contrasts,
    compare_router_pair_fixed_budget,
    evaluate_proposal_fixed_budget,
    evaluate_rq2_dual_oracle,
    select_topk_mask,
    verify_proposal_invariants,
)
from .policies import Rule, build_proposal_online_rules, offline_outcomes
from .report import (
    build_proposal_table1_data_split,
    build_proposal_table2_clean_accuracy,
    paired_oof_bootstrap,
    paired_rq2_oracle_bootstrap,
    plot_proposal_figure1_dual_oracle,
    plot_proposal_figure2_timely_accuracy,
    summarize_rq3_online,
    write_proposal_summary,
    write_table,
)
from .routers import (
    PROPOSAL_ALL_ROUTERS,
    PROPOSAL_DISPLAY_LABELS,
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
) -> dict:
    """Build locked configuration for proposal execution in smoke_test or full mode."""
    if run_mode not in {"smoke_test", "full"}:
        raise ValueError(f"run_mode must be 'smoke_test' or 'full', got {run_mode!r}")
    if smoke_data_mode not in {"synthetic", "dataset"}:
        raise ValueError(f"smoke_data_mode must be 'synthetic' or 'dataset', got {smoke_data_mode!r}")

    raw = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(raw)
    p = copy.deepcopy(cfg.get("proposal", {}))
    p.setdefault("historical_commit_sha", HISTORICAL_COMMIT_SHA)
    p.setdefault("baseline_git_sha", "e357f23906ac1623b1a6ab7634814ee2534a0747")
    p.setdefault("outer_folds", 3)
    p.setdefault("primary_seed", 17)
    p.setdefault("tie_break_seed", 202604)
    p.setdefault("inner_backbone_fraction", 0.70)
    p.setdefault("inner_dev_fit_fraction", 0.15)
    p.setdefault("inner_dev_cal_fraction", 0.15)
    p.setdefault("train_val_fraction", 0.15)
    p.setdefault("expected_pilot_count", 261)
    p.setdefault("primary_fusion", "mean")
    p.setdefault("defer_budget", 0.10)
    p.setdefault("clean_sensitivity_budgets", [0.05, 0.10, 0.25])
    p.setdefault("alpha_grid", [0.1, 1.0, 10.0, 100.0])
    p.setdefault("alpha_tie_rule", "smallest_alpha")
    p.setdefault("bootstrap_samples_full", 10000)
    p.setdefault("bootstrap_samples_smoke", 100)
    p.setdefault("practical_margin_pp", 1.0)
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

    p["run_mode"] = run_mode
    p["smoke_data_mode"] = smoke_data_mode
    p["allow_unverified_pilot"] = bool(allow_unverified_pilot)
    p["reconstruct_pilot_from_legacy_seed"] = bool(reconstruct_pilot_from_legacy_seed)
    p["bootstrap_samples"] = int(p["bootstrap_samples_smoke"] if run_mode == "smoke_test" else p["bootstrap_samples_full"])
    p["eval_conditions"] = dict(p["eval_conditions_smoke"] if run_mode == "smoke_test" else p["eval_conditions_full"])

    cfg["proposal"] = p
    cfg["run_mode"] = run_mode
    cfg["primary_fusion"] = str(p["primary_fusion"])
    cfg["fusion"] = "mean_logits"
    cfg["defer_budget"] = float(p["defer_budget"])
    cfg["alpha_grid"] = [float(a) for a in p["alpha_grid"]]
    cfg["seeds"] = [int(p["primary_seed"])]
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
) -> dict:
    """Stage 0: resolve config, data root, output dir, SHA provenance, and determinism."""
    cfg = make_proposal_config(
        run_mode=run_mode,
        base_config_path=config_path,
        smoke_data_mode=smoke_data_mode,
        allow_unverified_pilot=allow_unverified_pilot,
        reconstruct_pilot_from_legacy_seed=reconstruct_pilot_from_legacy_seed,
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

    if run_mode == "smoke_test" and smoke_data_mode == "synthetic" and data_path is None:
        synth_info = create_synthetic_proposal_dataset(out_path / "synthetic_data", seed=int(cfg["proposal"]["primary_seed"]))
        data_root = synth_info["data_root"]
        if resolved_pilot_manifest is None:
            resolved_pilot_manifest = synth_info["pilot_manifest_path"]
    else:
        if data_path is None:
            raise ValueError("data_path is required when smoke_data_mode='dataset' or run_mode='full'")
        data_root = dataset_root(data_path)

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
    data_sha = file_hash(data_root / "Train.csv")

    provenance = {
        "historical_commit_sha": str(cfg["proposal"]["historical_commit_sha"]),
        "baseline_git_sha": str(cfg["proposal"]["baseline_git_sha"]),
        "current_git_sha": current_git_sha,
        "code_sha": code_sha,
        "config_sha": config_sha,
        "data_sha": data_sha,
        "run_mode": run_mode,
        "smoke_data_mode": smoke_data_mode,
        "data_root": str(data_root),
        "out_dir": str(out_path),
        "old_results_dir": str(resolved_old_results) if resolved_old_results else None,
        "pilot_manifest_path": str(resolved_pilot_manifest) if resolved_pilot_manifest else None,
        "pilot_ids_sha_expected": pilot_ids_sha,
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


def setup_notebook_run(
    run_mode: str | None = None,
    repo: Path | str | None = None,
    smoke_data_mode: str | None = None,
    reconstruct_pilot_from_legacy_seed: bool = True,
) -> dict:
    """One-call setup for Kaggle/local notebook runs (auto-discovers GTSRB and optional old_results)."""
    mode = run_mode or os.environ.get("VOI_RUN_MODE", "full")
    smoke_mode = smoke_data_mode or os.environ.get("VOI_SMOKE_DATA_MODE", "synthetic")
    allow_unverified = os.environ.get("VOI_ALLOW_UNVERIFIED_PILOT", "0") == "1"
    repo_path = Path(repo).resolve() if repo is not None else REPO

    data_env = _clean_env_path("VOI_DATA")
    if data_env:
        data_arg = data_env
    elif mode == "full" or smoke_mode == "dataset":
        data_arg = "/kaggle/input"
    else:
        data_arg = None

    if data_arg is None:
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

    default_out = "/kaggle/working/results_proposal" if mode == "full" else "/kaggle/working/results_proposal_smoke"
    out_arg = _clean_env_path("VOI_PROPOSAL_OUT") or default_out

    ctx = stage0_setup_and_provenance(
        run_mode=mode,
        data_path=data_arg,
        out_dir=out_arg,
        config_path=repo_path / "configs/gtsrb.yaml",
        smoke_data_mode=smoke_mode,
        old_results_dir=old_results_env,
        pilot_manifest_path=pilot_manifest_env,
        pilot_ids_sha=pilot_ids_sha_env,
        allow_unverified_pilot=allow_unverified,
        reconstruct_pilot_from_legacy_seed=reconstruct_pilot_from_legacy_seed,
    )
    print(
        f"Mode={ctx['cfg']['run_mode']} | SmokeData={smoke_mode} | Device={ctx['device']} | "
        f"Out={ctx['out_dir']} | GitSHA={ctx['provenance']['current_git_sha'][:10]} | "
        f"CodeSHA={ctx['code_sha'][:10]} | DataSHA={ctx['data_sha'][:10]} | "
        f"OldResults={old_results_env}"
    )
    return ctx


def stage1_inventory_pilot_and_lock(ctx: dict) -> dict:
    """Stage 1: inventory Train.csv, exclude verified historical pilot tracks, and lock 3-fold split."""
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    data_root = Path(ctx["data_root"])
    expected_pilot_count = int(p_cfg.get("expected_pilot_count", 261))
    is_full_strict = (cfg["run_mode"] == "full") and (not bool(p_cfg.get("allow_unverified_pilot", False)))
    allow_seed_recon = bool(p_cfg.get("reconstruct_pilot_from_legacy_seed", False))

    pre_dedup_df, pre_excl_df, scan_meta = scan_tracks_pre_dedup(data_root, cfg)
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

    manifest_df, all_exclusions_df, rare_df, split_summary = build_proposal_manifest(
        pre_dedup_df,
        pilot_info,
        cfg,
        exclusions_df=pre_excl_df,
        pre_dedup_df=pre_dedup_df,
    )
    # Build inventory summary & per-class counts consistently after pilot-first deduplication.
    pilot_rows_in_inv = pre_dedup_df[pre_dedup_df["track_id"].astype(str).isin(set(pilot_info.get("pilot_ids", [])))]
    valid_after_pilot_dedup = pd.concat(
        [pilot_rows_in_inv, manifest_df[pre_dedup_df.columns]], ignore_index=True
    ).drop_duplicates(subset=["track_id"])
    _, _, class_counts_df, inv_summary = _build_inventory_outputs(
        valid_after_pilot_dedup, all_exclusions_df.to_dict("records"), scan_meta
    )
    pool_cls_counts = manifest_df.groupby("class_id")["track_id"].nunique().to_dict() if not manifest_df.empty else {}
    class_counts_df["pool_tracks"] = class_counts_df["class_id"].map(lambda c: int(pool_cls_counts.get(int(c), 0)))
    inv_summary.update(split_summary)
    inv_summary["pilot_info"] = {
        k: v for k, v in pilot_info.items() if k not in ("pilot_ids", "pilot_pixel_hashes", "pilot_inventory_records")
    }

    write_table(manifest_df, out_dir / "manifest.csv")
    write_table(all_exclusions_df, out_dir / "inventory_exclusions.csv")
    write_table(class_counts_df, out_dir / "inventory_class_counts.csv")
    write_table(rare_df, out_dir / "rare_class_exceptions.csv")
    pilot_audit_recs = pilot_info.get("pilot_inventory_records") or []
    if pilot_audit_recs:
        pd.DataFrame(pilot_audit_recs).to_csv(out_dir / "pilot_excluded_ids.csv", index=False)
    else:
        pd.DataFrame({"track_id": pilot_info.get("pilot_ids", [])}).to_csv(
            out_dir / "pilot_excluded_ids.csv", index=False
        )
    save_json(out_dir / "inventory_summary.json", _to_builtin(inv_summary))

    manifest_sha = digest(manifest_df.to_dict("records"))
    tie_map_sha = digest(
        manifest_df[["track_id", "tie_break_key"]].sort_values("track_id").to_dict("records")
    )
    lock_payload = _to_builtin({
        "run_mode": cfg["run_mode"],
        "historical_commit_sha": p_cfg["historical_commit_sha"],
        "code_sha": ctx["code_sha"],
        "config_sha": ctx["config_sha"],
        "data_sha": ctx["data_sha"],
        "manifest_sha": manifest_sha,
        "tie_map_sha": tie_map_sha,
        "pilot_ids_sha": pilot_info.get("pilot_ids_sha"),
        "pilot_verified": bool(pilot_info.get("verified")),
        "n_pilot_excluded": int(pilot_info.get("n_pilot", 0)),
        "outer_folds": int(p_cfg["outer_folds"]),
        "primary_seed": int(p_cfg["primary_seed"]),
        "tie_break_seed": int(p_cfg["tie_break_seed"]),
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


def _fold_required_files(fold_dir: Path) -> list[Path]:
    return [
        fold_dir / "checkpoint.pt",
        fold_dir / "fold_routers.json",
        fold_dir / "fold_rules.json",
        fold_dir / "fold_alpha_selection.csv",
        fold_dir / "oof_tracks.parquet",
        fold_dir / "cal_tracks.parquet",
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


def run_fold_worker(work_dir: Path, fold_id: int, device_str: str = "cpu") -> dict:
    """Train/resume one outer fold, cache logits, fit clean routers, and write OOF predictions."""
    work_dir = Path(work_dir).resolve()
    cfg = json.loads((work_dir / "locked_config.json").read_text(encoding="utf-8"))
    prov = json.loads((work_dir / "provenance.json").read_text(encoding="utf-8"))
    lock = json.loads((work_dir / "protocol_lock.json").read_text(encoding="utf-8"))
    manifest_df = read_manifest_csv(work_dir / "manifest.csv")

    lock_sha = lock["protocol_lock_sha"]
    fold_dir = work_dir / "folds" / f"fold_{int(fold_id)}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    if _is_fold_complete(fold_dir, lock_sha):
        return json.loads((fold_dir / "fold_done.json").read_text(encoding="utf-8"))

    p_cfg = cfg["proposal"]
    seed = int(p_cfg["primary_seed"])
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
        seed=seed,
        train_ids=tr_fit["track_id"].tolist(),
        val_ids=tr_val["track_id"].tolist(),
        code_sha=prov["code_sha"],
        config_sha=prov["config_sha"],
        data_sha=prov["data_sha"],
    )

    def _progress(stage, eta):
        if stage is not None:
            print(f"[fold {fold_id} @ {device}] {stage} (eta={eta:.1f}s)", flush=True)

    model, ckpt_sha, ckpt_path, train_stats = prepare_fold_model(
        data_root, tr_fit, tr_val, cfg, int(fold_id), seed, meta, device, fold_dir, _progress
    )

    eval_conds = dict(p_cfg["eval_conditions"])
    dev_conds = dict(p_cfg["dev_conditions"])
    all_conds = {**dev_conds, **eval_conds}
    req_pairs = _required_frame_mode_pairs(all_conds)

    # Cache logits per (frame, mode) strictly for dev + test tracks (reused across conditions sharing F0/F15).
    infer_mask = manifest_df[role_col].isin(["dev_fit", "dev_cal", "test"]).to_numpy()
    infer_tbl = manifest_df[infer_mask].reset_index(drop=True)
    cache_identity = {
        "protocol_lock_sha": lock_sha,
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
            data_root, infer_tbl, model, device, cfg, cache_dir, cache_identity, int(fold_id), int(frame), str(mode), lambda: None, with_quality=False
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
        out["seed"] = int(seed)
        out["condition"] = str(cond_name)
        out["roi_source"] = ROI_SOURCE_GT
        return out

    dev_fit_clean = _build_condition_frame("dev_fit", "clean_clean", "clean", "clean")
    dev_cal_clean = _build_condition_frame("dev_cal", "clean_clean", "clean", "clean")

    # Fit all 7 Ridge router variants on clean_clean dev_fit and select alpha on clean_clean dev_cal.
    bundle, alpha_recs = fit_proposal_routers(dev_fit_clean, dev_cal_clean, cfg, fold=int(fold_id), seed=seed)
    save_json(fold_dir / "fold_routers.json", _to_builtin(bundle.to_dict()))
    write_table(pd.DataFrame(alpha_recs), fold_dir / "fold_alpha_selection.csv")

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
            raise AssertionError(f"Fold {fold_id} missing expected output file {req_p}")

    done_payload = _to_builtin({
        "fold": int(fold_id),
        "seed": int(seed),
        "device": str(device),
        "protocol_lock_sha": lock_sha,
        "checkpoint_sha": ckpt_sha,
        "checkpoint_path": str(ckpt_path),
        "train_stats": train_stats,
        "selected_alphas": bundle.selected_alphas,
        "n_test_tracks": int(len(test_tbl)),
        "completed_at_epoch_s": float(time.time()),
    })
    save_json(fold_dir / "fold_done.json", done_payload)
    return done_payload


def stage2_pilot_replay_and_train_folds(ctx: dict, s1: dict) -> dict:
    """Stage 2: run optional pilot replay and train/recover all 3 outer folds (T4x2 parallel if available)."""
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    data_root = Path(ctx["data_root"])
    lock_sha = s1["protocol_lock_sha"]

    pilot_res = run_pilot_clean_replay(
        data_root=data_root,
        cfg=cfg,
        out_dir=out_dir,
        old_results_dir=ctx.get("old_results_dir"),
        pilot_manifest_path=ctx.get("pilot_manifest_path"),
        device=ctx["device"],
        pool_n=len(s1["manifest_df"]),
    )

    outer_folds = int(p_cfg["outer_folds"])
    pending = [f for f in range(outer_folds) if not _is_fold_complete(out_dir / "folds" / f"fold_{f}", lock_sha)]
    n_gpus = torch.cuda.device_count() if ctx["device"].type == "cuda" else 0

    if n_gpus >= 2 and len(pending) >= 2:
        # Spawn one worker process per T4 (2 concurrent workers), then assign 3rd fold to freed GPU.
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
                        raise RuntimeError(f"Fold worker {f_id} on cuda:{gpu_idx} exited with code {rc}")
                    finished_gpu = gpu_idx
                    break
            if finished_gpu is not None:
                del active[finished_gpu]
                if queue:
                    next_f = queue.pop(0)
                    cmd = [
                        sys.executable, "-m", "voi.proposal_pipeline",
                        "--worker-fold", str(next_f),
                        "--work-dir", str(out_dir),
                        "--device", f"cuda:{finished_gpu}",
                    ]
                    active[finished_gpu] = (next_f, subprocess.Popen(cmd, env=env))
            else:
                time.sleep(1.0)
    else:
        for f_id in pending:
            run_fold_worker(out_dir, f_id, str(ctx["device"]))

    fold_records = {}
    train_stats_rows = []
    for f_id in range(outer_folds):
        f_dir = out_dir / "folds" / f"fold_{f_id}"
        if _is_fold_complete(f_dir, lock_sha):
            done = json.loads((f_dir / "fold_done.json").read_text(encoding="utf-8"))
            fold_records[f_id] = done
            ts = dict(done.get("train_stats", {}))
            ts["fold"] = int(f_id)
            ts["device"] = done.get("device")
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
        "elapsed_stage2_s": elapsed_s,
        "observed_fold_train_s_sum": total_train_s,
        "observed_mean_seconds_per_epoch": float(train_stats_df["seconds_per_epoch"].mean()) if ("seconds_per_epoch" in train_stats_df.columns and not train_stats_df.empty) else 0.0,
        "peak_vram_mb_max": float(train_stats_df["peak_vram_mb"].max()) if ("peak_vram_mb" in train_stats_df.columns and not train_stats_df.empty) else 0.0,
        "full_online_replay_cells": int(n_pool * len(p_cfg["eval_conditions"]) * n_rq3_policies),
        "full_eval_conditions_count": int(n_eval_conds),
        "budget_hours": float(p_cfg.get("budget_hours", 10.0)),
    }
    save_json(out_dir / "eta_estimate.json", _to_builtin(eta_info))

    return {
        "pilot_status": pilot_res,
        "fold_records": fold_records,
        "train_stats_df": train_stats_df,
        "eta_info": eta_info,
    }


def stage3_fit_routers_and_rq1(ctx: dict, s1: dict, s2: dict) -> dict:
    """Stage 3: pool OOF per-track logs and compute RQ1 fixed-budget tables, ablations, and shift checks."""
    del s1, s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    lock_sha = json.loads((out_dir / "protocol_lock.json").read_text(encoding="utf-8"))["protocol_lock_sha"]
    outer_folds = int(p_cfg["outer_folds"])

    oof_parts, cal_parts, alpha_parts = [], [], []
    completed_folds = []
    for f_id in range(outer_folds):
        f_dir = out_dir / "folds" / f"fold_{f_id}"
        if not _is_fold_complete(f_dir, lock_sha):
            continue
        completed_folds.append(f_id)
        oof_parts.append(pd.read_parquet(f_dir / "oof_tracks.parquet"))
        cal_parts.append(pd.read_parquet(f_dir / "cal_tracks.parquet"))
        alpha_parts.append(pd.read_csv(f_dir / "fold_alpha_selection.csv"))

    if not oof_parts:
        raise RuntimeError("No completed folds found to aggregate in Stage 3")

    oof_df = pd.concat(oof_parts, ignore_index=True)
    cal_df = pd.concat(cal_parts, ignore_index=True)
    alpha_df = pd.concat(alpha_parts, ignore_index=True)

    # Save per-track logs BEFORE computing any summary tables.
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

    budget_sens_contrasts_df = build_budget_sensitivity_contrasts(
        clean_sens_df,
        budgets=tuple(float(b) for b in p_cfg["clean_sensitivity_budgets"]),
        primary_budget=float(p_cfg["defer_budget"]),
        condition="clean_clean",
        group_col="fold",
    )
    write_table(budget_sens_contrasts_df, out_dir / "rq1_budget_sensitivity_contrasts.csv")

    inv_res = verify_proposal_invariants(
        oof_df,
        router_keys=PROPOSAL_ALL_ROUTERS,
        budget=float(p_cfg["defer_budget"]),
        condition_pairs=[tuple(p) for p in p_cfg["rq2_pairs"]],
        group_col="fold",
        rng_seed=int(p_cfg["primary_seed"]),
    )

    return {
        "completed_folds": completed_folds,
        "oof_df": oof_df,
        "clean_oof": clean_oof,
        "fixed_clean_10": fixed_clean_10,
        "clean_sens_df": clean_sens_df,
        "shift_df": shift_df,
        "breakdown_df": breakdown_df,
        "pair_breakdowns": pair_breakdowns,
        "fold_contrasts_df": fold_contrasts_df,
        "roi_vs_conf_overlap_df": roi_vs_conf_overlap_df,
        "budget_sens_contrasts_df": budget_sens_contrasts_df,
        "invariants": inv_res,
    }


def stage4_rq2_bootstrap_and_rq3_online(ctx: dict, s1: dict, s2: dict, s3: dict) -> dict:
    """Stage 4: RQ2 Dual-Oracle, stratified-by-fold paired bootstrap, and RQ3 single-GPU online replay."""
    del s1, s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    oof_df = s3["oof_df"]
    present_conds = set(oof_df["condition"].astype(str))

    # 1. RQ2 Dual-Oracle + bootstrap (on available F0-matched condition pairs).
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
            bootstrap_seed=int(p_cfg["primary_seed"]),
            group_col="fold",
        )
    else:
        rq2_df = pd.DataFrame()
        rq2_by_fold_df = pd.DataFrame()
        rq2_boot_df = pd.DataFrame()
    write_table(rq2_df, out_dir / "rq2_dual_oracle.csv")
    write_table(rq2_by_fold_df, out_dir / "rq2_dual_oracle_by_fold.csv")
    write_table(rq2_boot_df, out_dir / "rq2_dual_oracle_bootstrap.csv")

    # 2. Paired OOF bootstrap on clean_clean@10% (primary H1 + Holm-adjusted secondary family).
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
    ]
    boot_df = paired_oof_bootstrap(
        oof_df,
        contrasts=contrasts,
        condition="clean_clean",
        budget=float(p_cfg["defer_budget"]),
        n_bootstrap=int(p_cfg["bootstrap_samples"]),
        bootstrap_seed=int(p_cfg["primary_seed"]),
        group_col="fold",
        practical_margin_pp=float(p_cfg.get("practical_margin_pp", 1.0)),
    )
    write_table(boot_df, out_dir / "oof_bootstrap_contrasts.csv")

    # 3. RQ3 online replay on a single idle device (never reusing pilot latency).
    data_root = Path(ctx["data_root"])
    online_device = torch.device("cuda:0" if ctx["device"].type == "cuda" else "cpu")
    eval_conds = dict(p_cfg["eval_conditions"])
    online_logs = []
    for f_id in s3["completed_folds"]:
        f_dir = out_dir / "folds" / f"fold_{f_id}"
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

        fold_oof = oof_df[oof_df["fold"] == f_id].reset_index(drop=True)
        fold_part = evaluate(
            online,
            fold_oof,
            eval_conds,
            rules,
            bundle,
            cfg,
            seed=int(p_cfg["primary_seed"]) + int(f_id),
            check_time=lambda: None,
        )
        fold_part["fold"] = int(f_id)
        fold_part["latency_source"] = f"measured_online_{online_device}"
        write_table(fold_part, part_path)
        online_logs.append(fold_part)

    online_df = pd.concat(online_logs, ignore_index=True) if online_logs else pd.DataFrame()
    write_table(online_df, out_dir / "online_tracks.parquet")
    rq3_summary_df, rq3_by_fold_df = summarize_rq3_online(online_df, group_col="fold")
    write_table(rq3_summary_df, out_dir / "appendix_rq3_online_cost.csv")
    write_table(rq3_by_fold_df, out_dir / "rq3_online_by_fold.csv")

    return {
        "rq2_df": rq2_df,
        "rq2_by_fold_df": rq2_by_fold_df,
        "rq2_boot_df": rq2_boot_df,
        "boot_df": boot_df,
        "online_df": online_df,
        "rq3_summary_df": rq3_summary_df,
        "rq3_by_fold_df": rq3_by_fold_df,
    }


def stage5_verify_and_export(ctx: dict, s1: dict, s2: dict, s3: dict, s4: dict) -> dict:
    """Stage 5: verify all 3 folds complete, export Tables 1-2, Figures 1-2, and audit sum(g)."""
    del s2
    cfg = ctx["cfg"]
    p_cfg = cfg["proposal"]
    out_dir = Path(ctx["out_dir"])
    outer_folds = int(p_cfg["outer_folds"])
    lock_sha = s1["protocol_lock_sha"]

    missing_folds = [f for f in range(outer_folds) if not _is_fold_complete(out_dir / "folds" / f"fold_{f}", lock_sha)]
    if missing_folds:
        status = {
            "complete": False,
            "missing_folds": missing_folds,
            "completed_folds": [f for f in range(outer_folds) if f not in missing_folds],
            "message": f"Chưa hoàn tất đủ {outer_folds} fold (thiếu {missing_folds}). Chạy lại để resume.",
        }
        save_json(out_dir / "status.json", status)
        return status

    table1_df = build_proposal_table1_data_split(
        s1["inventory_summary"],
        s1["manifest_df"],
        s1["rare_exceptions_df"],
        s1["pilot_info"],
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

    summary_md = write_proposal_summary(
        out_dir,
        table1_df,
        table2_df,
        s4["rq2_df"],
        s4["rq3_summary_df"],
        s4["boot_df"],
        meta={
            "run_mode": cfg["run_mode"],
            "historical_commit_sha": p_cfg["historical_commit_sha"],
            "current_git_sha": ctx["provenance"]["current_git_sha"],
            "primary_seed": int(p_cfg["primary_seed"]),
            "primary_fusion": str(p_cfg["primary_fusion"]),
            "bootstrap_samples": int(p_cfg["bootstrap_samples"]),
        },
    )
    status = {
        "complete": True,
        "missing_folds": [],
        "completed_folds": list(range(outer_folds)),
        "table1_path": str(out_dir / "table1_data_split.csv"),
        "table2_path": str(out_dir / "table2_clean_accuracy.csv"),
        "figure1_path": str(fig1_path) if fig1_path else None,
        "figure2_path": str(fig2_path) if fig2_path else None,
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
        "pooled_overlap_fixed_diff": int(ov_fixed_diff),
        "pooled_overlap_intro_diff": int(ov_intro_diff),
        "pooled_overlap_net_gain_diff": int(ov_net_diff),
        "all_invariants_passed": True,
        "matches_seed17_reference_run": bool(
            k_by_fold == [35, 35, 35]
            and int(fc_pooled["n_tracks"]) == 1046
            and roi_minus_margin_val == -7
            and roi_minus_g0_val == 2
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
        p_sens = resolved_save_dir / "rq1_budget_sensitivity_contrasts.csv"
        write_table(fold_contrasts_df, p_fc)
        write_table(roi_vs_conf_overlap_df, p_ov)
        write_table(budget_sens_contrasts_df, p_sens)
        output_paths = {
            "rq1_fold_contrasts": str(p_fc),
            "rq1_roi_vs_confidence_overlap": str(p_ov),
            "rq1_budget_sensitivity_contrasts": str(p_sens),
        }

    return {
        "fold_contrasts_df": fold_contrasts_df,
        "roi_vs_conf_overlap_df": roi_vs_conf_overlap_df,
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
    device_str: str | None = None,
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
        device_str=device_str,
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
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.worker_fold is not None:
        if not args.work_dir:
            raise ValueError("--work-dir is required with --worker-fold")
        run_fold_worker(Path(args.work_dir), int(args.worker_fold), str(args.device))


if __name__ == "__main__":
    _main()
