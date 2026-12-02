"""Orchestration helpers for the 6-cell fixed-budget & online T4 GTSRB benchmark."""
from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
import yaml

from .backbone import cached_frames, checkpoint_meta, make_model, prepare_model
from .benchmark import Online, evaluate
from .data import COLUMNS, CONDITIONS, OOD, digest, file_hash
from .fixed_budget import BASELINE_GIT_SHA, PRIMARY_BUDGET, PRIMARY_FUSION, TABLE2_POLICIES, budget_k
from .fusion import FUSION_MODES, tune_fusion_tau
from .policies import Rule, budget_rule, offline_outcomes
from .routers import examples, offline_all_modes, select_zero_cost_routers


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_benchmark_config(
    run_mode: str,
    base_config_path,
    eval_role: str = "exploratory",
    equivalence_margin_pp: float | None = None,
) -> dict:
    """Build locked benchmark configuration for smoke_test or full execution."""
    if run_mode not in {"smoke_test", "full"}:
        raise ValueError(f"RUN_MODE must be 'smoke_test' or 'full', got {run_mode!r}")
    if eval_role not in {"exploratory", "confirmatory"}:
        raise ValueError(f"EVAL_ROLE must be 'exploratory' or 'confirmatory', got {eval_role!r}")

    cfg = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    cfg["primary_fusion"] = PRIMARY_FUSION
    cfg["defer_budget"] = PRIMARY_BUDGET
    cfg["fixed_budget_sensitivity"] = [0.05, 0.10, 0.25]
    cfg["comparisons"] = [["margin", "confidence"], ["ridge_basic", "margin"]]
    cfg["dev_id_conditions"] = dict(CONDITIONS)
    cfg["run_mode"] = run_mode
    cfg["eval_role"] = eval_role
    cfg["baseline_git_sha"] = BASELINE_GIT_SHA
    cfg["equivalence_margin_pp"] = None if equivalence_margin_pp is None else float(equivalence_margin_pp)

    if run_mode == "smoke_test":
        cfg["seeds"] = [17]
        cfg["eval_id_conditions"] = {"clean_clean": CONDITIONS["clean_clean"]}
        cfg["eval_ood_conditions"] = {}
        cfg["bootstrap_samples"] = 100
    else:
        cfg["seeds"] = [17, 29, 42]
        cfg["eval_id_conditions"] = dict(CONDITIONS)
        cfg["eval_ood_conditions"] = dict(OOD)
        cfg["bootstrap_samples"] = 10000
    return cfg


def annotate_manifest_eval_role(
    table: pd.DataFrame,
    eval_role: str = "exploratory",
    confirmatory_track_ids=None,
) -> pd.DataFrame:
    """Return a copy of manifest with explicit exploratory/confirmatory split status."""
    if eval_role not in {"exploratory", "confirmatory"}:
        raise ValueError(f"Unknown eval_role: {eval_role!r}")
    out = table[COLUMNS].copy()
    roles = np.where(out["split"].eq("eval"), eval_role, "non_eval")
    if confirmatory_track_ids is not None:
        conf_set = set(str(t) for t in confirmatory_track_ids)
        is_eval = out["split"].eq("eval").to_numpy()
        is_conf = out["track_id"].astype(str).isin(conf_set).to_numpy()
        roles = np.where(~is_eval, "non_eval", np.where(is_conf, "confirmatory", "exploratory"))
    out["eval_role"] = roles
    return out


def verify_or_write_protocol_lock(
    out_dir,
    lock_payload: dict,
    eval_role: str = "exploratory",
    lock_path=None,
) -> dict:
    """Persist exploratory protocol lock or verify immutable match before confirmatory eval."""
    out_dir = Path(out_dir)
    target = Path(lock_path) if lock_path else (out_dir / "protocol_lock.json")
    lock_sha = digest(lock_payload)
    record = {
        "eval_role": eval_role,
        "protocol_lock_sha": lock_sha,
        "payload": lock_payload,
    }
    if eval_role == "confirmatory":
        if not target.is_file():
            raise ValueError(
                f"Confirmatory run requires an existing protocol_lock.json at {target}; "
                "lock protocol in exploratory mode before opening confirmatory labels."
            )
        existing = json.loads(target.read_text(encoding="utf-8"))
        saved_payload = existing.get("payload")
        if saved_payload != lock_payload:
            diffs = [
                k for k in sorted(set(lock_payload) | set(saved_payload or {}))
                if (saved_payload or {}).get(k) != lock_payload.get(k)
            ]
            raise ValueError(f"Protocol lock mismatch before opening confirmatory labels: {diffs}")
        return existing

    save_json(target, record)
    return record


def required_frame_mode_pairs(cfg: dict) -> list[tuple[int, str]]:
    """Return sorted unique (frame, corruption_mode) pairs needed across dev and eval."""
    pairs = set()
    for cond_map_key in ("dev_id_conditions", "eval_id_conditions", "eval_ood_conditions"):
        cond_map = cfg.get(cond_map_key) or {}
        for m0, m15 in cond_map.values():
            pairs.add((0, str(m0)))
            pairs.add((15, str(m15)))
    return sorted(pairs)


def _validate_old_results_for_cache(old_results: Path, table: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    prov_path = old_results / "provenance.json"
    proto_path = old_results / "protocol.json"
    man_path = old_results / "manifest.csv"
    if not (prov_path.is_file() and proto_path.is_file() and man_path.is_file()):
        raise ValueError(f"old_results directory {old_results} is missing manifest.csv, provenance.json, or protocol.json")

    old_prov = json.loads(prov_path.read_text(encoding="utf-8"))
    old_proto = json.loads(proto_path.read_text(encoding="utf-8"))
    old_manifest = pd.read_csv(man_path, dtype={"track_id": str})

    for col in COLUMNS:
        if col not in old_manifest.columns:
            raise ValueError(f"old_results manifest missing column {col}")
    if len(old_manifest) != len(table):
        raise ValueError(f"Manifest length mismatch: old={len(old_manifest)} vs current={len(table)}")

    for col in ["class_id", "track_id", "frame0", "frame15", "split"]:
        if not old_manifest[col].astype(str).equals(table[col].astype(str)):
            raise ValueError(f"Manifest order/membership/split mismatch in column {col}")
    if not np.allclose(
        old_manifest["log_roi_area"].astype(float),
        table["log_roi_area"].astype(float),
        rtol=1e-6,
        atol=1e-9,
    ):
        raise ValueError("Manifest log_roi_area mismatch with old_results")

    split_sha = digest(table[COLUMNS].to_dict("records"))
    if old_prov.get("manifest_sha") and old_prov["manifest_sha"] != split_sha:
        raise ValueError("old_results provenance manifest_sha differs from current manifest")

    old_cfg = old_proto.get("config", {})
    preprocess_keys = (
        "image_size",
        "crop",
        "normalize_mean",
        "normalize_std",
        "corruption_version",
        "gaussian_radius",
        "motion_width",
        "local_contrast_window",
    )
    for k in preprocess_keys:
        if k in old_cfg and old_cfg[k] != cfg.get(k):
            raise ValueError(f"Preprocessing/corruption mismatch on {k}: old={old_cfg[k]} vs new={cfg.get(k)}")

    return old_prov, old_proto


def _load_validated_npz(npz_path: Path, expected_key: str, n_rows: int, frame: int):
    if not npz_path.is_file():
        return None
    with np.load(npz_path, allow_pickle=False) as data:
        if str(data["key"]) != expected_key:
            raise ValueError(f"Cache key mismatch in {npz_path}")
        logits = np.asarray(data["logits"], dtype=np.float32)
        q = np.asarray(data["q"], dtype=np.float64)
    if logits.shape != (n_rows, 43) or not np.all(np.isfinite(logits)):
        raise ValueError(f"Invalid cached logits shape/values in {npz_path}: {logits.shape}")
    if frame == 0 and (q.shape != (n_rows, 3) or not np.all(np.isfinite(q))):
        raise ValueError(f"Invalid cached quality features in {npz_path}: {q.shape}")
    return logits, q


def _find_compatible_checkpoint(seed: int, meta: dict, out_dir: Path, old_results: Path | None, checkpoints: Path | None):
    candidates = []
    if checkpoints is not None:
        p = Path(checkpoints) / f"seed-{seed}.pt"
        if p.is_file():
            candidates.append(p)
    if old_results is not None:
        old_seed_dir = old_results / "cache" / str(seed)
        if old_seed_dir.is_dir():
            candidates.extend(sorted(old_seed_dir.glob("resnet18-*.pt")))
    local_seed_dir = out_dir / "cache" / str(seed)
    if local_seed_dir.is_dir():
        candidates.extend(sorted(local_seed_dir.glob("resnet18-*.pt")))

    for cand in candidates:
        state = torch.load(cand, weights_only=True, map_location="cpu")
        if state.get("meta") == meta:
            return cand, state
    return None, None


def recover_or_build_seed_cache(
    root: Path,
    table: pd.DataFrame,
    cfg: dict,
    seed: int,
    split_sha: str,
    device: torch.device,
    out_dir: Path,
    old_results=None,
    checkpoints=None,
    required_pairs=None,
) -> dict:
    """Recover cached logits from old_results/out_dir, regenerate from checkpoint, or retrain."""
    root = Path(root)
    out_dir = Path(out_dir)
    old_dir = Path(old_results) if old_results else None
    ckpt_dir = Path(checkpoints) if checkpoints else None
    pairs = list(required_pairs) if required_pairs is not None else required_frame_mode_pairs(cfg)
    n_rows = len(table)

    old_prov = old_proto = None
    if old_dir is not None and (old_dir / "provenance.json").is_file():
        old_prov, old_proto = _validate_old_results_for_cache(old_dir, table[COLUMNS], cfg)

    cache = {}
    ckpt_path = None
    ckpt_sha = None
    train_stats = {}
    meta = checkpoint_meta(cfg, split_sha, seed)

    # 1. Try loading from old_results cache first.
    if old_prov is not None and old_proto is not None:
        seed_ckpt_info = old_prov.get("checkpoints", {}).get(str(seed), {})
        old_ckpt_sha = seed_ckpt_info.get("sha256")
        if old_ckpt_sha:
            old_key = {
                "run": old_prov["identity"],
                "config": old_prov["config_sha"],
                "split": old_prov["manifest_sha"],
                "seed": int(seed),
                "checkpoint": old_ckpt_sha,
                "corruption": old_proto["config"]["corruption_version"],
                "features": "roi-lap-lc-v1",
            }
            old_cache_dir = old_dir / "cache" / str(seed)
            for frame, mode in pairs:
                k_hex = digest([old_key, int(frame), str(mode)])
                loaded = _load_validated_npz(old_cache_dir / f"{k_hex}.npz", k_hex, n_rows, int(frame))
                if loaded is not None:
                    cache[(int(frame), str(mode))] = loaded
            ckpt_sha = old_ckpt_sha
            if seed_ckpt_info.get("path"):
                ckpt_path = Path(seed_ckpt_info["path"])
            train_stats = dict(old_proto.get("seeds", {}).get(str(seed), {}).get("train_stats", {}))

    # 2. Try loading any remaining missing pairs from local out_dir cache.
    local_dir = out_dir / "cache" / str(seed)
    local_dir.mkdir(parents=True, exist_ok=True)
    cand_ckpt, cand_state = _find_compatible_checkpoint(seed, meta, out_dir, old_dir, ckpt_dir)
    if cand_ckpt is not None:
        cand_sha = file_hash(cand_ckpt)
        if ckpt_sha is None:
            ckpt_sha = cand_sha
            ckpt_path = cand_ckpt
            train_stats = dict(cand_state.get("train_stats", {}))
        elif ckpt_path is None or not Path(ckpt_path).is_file():
            ckpt_path = cand_ckpt
        local_key = {
            "config": digest(cfg),
            "split": split_sha,
            "seed": int(seed),
            "checkpoint": cand_sha,
            "corruption": cfg["corruption_version"],
            "features": "roi-lap-lc-v1",
        }
        for frame, mode in pairs:
            if (int(frame), str(mode)) in cache:
                continue
            k_hex = digest([local_key, int(frame), str(mode)])
            loaded = _load_validated_npz(local_dir / f"{k_hex}.npz", k_hex, n_rows, int(frame))
            if loaded is not None:
                cache[(int(frame), str(mode))] = loaded
    else:
        local_key = None

    missing = [pair for pair in pairs if pair not in cache]
    if not missing:
        recovery_mode = "recovered_cached_logits"
    elif cand_ckpt is not None and cand_state is not None:
        model = make_model(cfg, False)
        model.load_state_dict(cand_state["state_dict"], strict=True)
        model = model.to(device).eval()
        ckpt_path = cand_ckpt
        ckpt_sha = file_hash(cand_ckpt)
        if not train_stats:
            train_stats = dict(cand_state.get("train_stats", {}))
        regen_key = {
            "config": digest(cfg),
            "split": split_sha,
            "seed": int(seed),
            "checkpoint": ckpt_sha,
            "corruption": cfg["corruption_version"],
            "features": "roi-lap-lc-v1",
        }
        for frame, mode in missing:
            cache[(int(frame), str(mode))] = cached_frames(
                root, table, model, device, cfg, local_dir, regen_key, int(frame), str(mode), lambda: None
            )
        recovery_mode = "regenerated_logits_from_checkpoint"
    else:
        model, ckpt_sha, ckpt_path, train_stats = prepare_model(
            root,
            table,
            cfg,
            seed,
            split_sha,
            device,
            local_dir,
            ckpt_dir,
            lambda _stage, _eta: None,
        )
        new_key = {
            "config": digest(cfg),
            "split": split_sha,
            "seed": int(seed),
            "checkpoint": ckpt_sha,
            "corruption": cfg["corruption_version"],
            "features": "roi-lap-lc-v1",
        }
        for frame, mode in missing:
            cache[(int(frame), str(mode))] = cached_frames(
                root, table, model, device, cfg, local_dir, new_key, int(frame), str(mode), lambda: None
            )
        recovery_mode = "retrained_new_run"

    # Final strict validation of all required pairs.
    for frame, mode in pairs:
        if (int(frame), str(mode)) not in cache:
            raise AssertionError(f"Missing cache pair {(frame, mode)} for seed {seed}")
        l_arr, q_arr = cache[(int(frame), str(mode))]
        if l_arr.shape != (n_rows, 43) or not np.all(np.isfinite(l_arr)):
            raise AssertionError(f"Invalid logits array for seed {seed}, pair {(frame, mode)}")
        if int(frame) == 0 and (q_arr.shape != (n_rows, 3) or not np.all(np.isfinite(q_arr))):
            raise AssertionError(f"Invalid quality array for seed {seed}, pair {(frame, mode)}")

    return {
        "seed": int(seed),
        "cache": cache,
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        "checkpoint_sha": ckpt_sha,
        "recovery_mode": recovery_mode,
        "train_stats": train_stats,
        "old_git_sha": old_prov.get("git_sha") if old_prov else None,
        "old_protocol": old_proto,
        "old_provenance": old_prov,
    }


def _build_table2_rules(dev_cal_rows: pd.DataFrame, cfg: dict, fusion_mode: str = PRIMARY_FUSION) -> list[Rule]:
    ids = dev_cal_rows["track_id"].to_numpy()
    k_def = budget_k(len(dev_cal_rows), float(cfg.get("defer_budget", PRIMARY_BUDGET)))
    g0_col = f"g0_{fusion_mode}" if f"g0_{fusion_mode}" in dev_cal_rows.columns else "g0"
    return [
        Rule("frame0", family="fixed", router="frame0"),
        Rule("frame15", family="fixed", router="frame15"),
        Rule(
            f"always_both__{fusion_mode}",
            family="fixed",
            router="always_both",
            fusion_mode=fusion_mode,
            fusion_tau=1.0,
        ),
        budget_rule(
            f"confidence__{fusion_mode}",
            -dev_cal_rows["max_prob"].to_numpy(),
            ids,
            k_def,
            family="defer1",
            router="confidence",
            fusion_mode=fusion_mode,
            fusion_tau=1.0,
        ),
        budget_rule(
            f"margin__{fusion_mode}",
            -dev_cal_rows["margin"].to_numpy(),
            ids,
            k_def,
            family="defer1",
            router="margin",
            fusion_mode=fusion_mode,
            fusion_tau=1.0,
        ),
        budget_rule(
            f"ridge_basic__{fusion_mode}",
            dev_cal_rows[g0_col].to_numpy(),
            ids,
            k_def,
            family="defer1",
            router="ridge_basic",
            fusion_mode=fusion_mode,
            fusion_tau=1.0,
            use_budget_cutoff=True,
        ),
    ]


def fit_and_score_seed(
    table: pd.DataFrame,
    cache: dict,
    cfg: dict,
    seed: int,
    costs_ms: dict,
    dev_conditions: dict,
    eval_conditions: dict,
) -> dict:
    """Fit Ridge basic on dev_fit, calibrate alpha & thresholds on dev_cal, then score eval."""
    primary_fusion = str(cfg.get("primary_fusion", PRIMARY_FUSION))
    fusion_modes = list(cfg.get("fusion_modes", [primary_fusion]))
    if primary_fusion not in fusion_modes:
        fusion_modes.append(primary_fusion)

    extra_modes = [m for m in fusion_modes if m != "mean" and m != "max_conf"]
    if extra_modes:
        locked_taus, _ = tune_fusion_tau(
            table,
            cache,
            dev_conditions,
            cfg.get("tau_grid", [0.5, 1.0, 2.0, 4.0, 8.0]),
            defer_budget=float(cfg.get("defer_budget", PRIMARY_BUDGET)),
            scope=str(cfg.get("tau_tune_scope", "always_both")),
        )
    else:
        locked_taus = {m: 1.0 for m in fusion_modes}

    dev_df = examples(
        table,
        cache,
        dev_conditions,
        fusion_modes=fusion_modes,
        locked_taus=locked_taus,
        primary_fusion=primary_fusion,
    )
    dev_fit_rows = dev_df[dev_df.split.eq("dev_fit")].reset_index(drop=True)
    dev_cal_rows = dev_df[dev_df.split.eq("dev_cal")].reset_index(drop=True)

    routers_by_mode = {}
    alpha_records = []
    for mode in fusion_modes:
        r_mode, recs = select_zero_cost_routers(dev_fit_rows, dev_cal_rows, cfg, seed, costs_ms, fusion_mode=mode)
        routers_by_mode[mode] = r_mode
        alpha_records.extend(recs)

    cal_offline = offline_all_modes(dev_cal_rows, routers_by_mode, primary_fusion)
    rules = _build_table2_rules(cal_offline, cfg, fusion_mode=primary_fusion)

    # Score eval strictly after fit and calibration are finished.
    eval_all = examples(
        table,
        cache,
        eval_conditions,
        fusion_modes=fusion_modes,
        locked_taus=locked_taus,
        primary_fusion=primary_fusion,
    )
    eval_only = eval_all[eval_all.split.eq("eval")].reset_index(drop=True)
    eval_scored = offline_all_modes(eval_only, routers_by_mode, primary_fusion)
    eval_scored["seed"] = int(seed)
    eval_scored["confidence_score"] = -eval_scored["max_prob"].astype(np.float64)
    eval_scored["margin_score"] = -eval_scored["margin"].astype(np.float64)
    g0_col = f"g0_{primary_fusion}" if f"g0_{primary_fusion}" in eval_scored.columns else "g0"
    eval_scored["ridge_score"] = eval_scored[g0_col].astype(np.float64)

    return {
        "seed": int(seed),
        "eval_scores": eval_scored,
        "routers_by_mode": routers_by_mode,
        "routers_primary": routers_by_mode[primary_fusion],
        "rules": rules,
        "alpha_records": alpha_records,
        "locked_taus": locked_taus,
        "dev_cal_rows": cal_offline,
    }


def load_old_online_logs(old_results_dir) -> pd.DataFrame | None:
    """Load track_results.parquet or parts/*.parquet from an existing results directory."""
    if not old_results_dir:
        return None
    old_dir = Path(old_results_dir)
    tr_path = old_dir / "track_results.parquet"
    if tr_path.is_file():
        return pd.read_parquet(tr_path)
    parts = sorted((old_dir / "parts").glob("*.parquet"))
    if parts:
        return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    return None


def _rule_matches_dict(rule: Rule, saved: dict) -> bool:
    if str(rule.name) != str(saved.get("name", "")) or str(rule.base_router()) != str(saved.get("router", "")):
        return False
    if bool(rule.enabled) != bool(saved.get("enabled", True)):
        return False
    if rule.base_router() in ("frame0", "frame15"):
        return True
    for k in ("fusion_mode", "tie_id"):
        if str(getattr(rule, k)) != str(saved.get(k, "")):
            return False
    if bool(rule.use_budget_cutoff) != bool(saved.get("use_budget_cutoff", False)):
        return False
    for k in ("cutoff", "fusion_tau"):
        if not np.isclose(float(getattr(rule, k)), float(saved.get(k, 0.0)), rtol=1e-9, atol=1e-12):
            return False
    saved_def = saved.get("defer_cutoff")
    if (rule.defer_cutoff is None) != (saved_def is None):
        return False
    if rule.defer_cutoff is not None and not np.isclose(float(rule.defer_cutoff), float(saved_def), rtol=1e-9, atol=1e-12):
        return False
    return True


def _can_reuse_old_policy_rows(
    old_sub: pd.DataFrame,
    cond_eval_df: pd.DataFrame,
    rule: Rule,
    routers_primary,
    seed: int,
    old_seed_proto: dict,
    old_ckpt_sha: str | None,
    curr_ckpt_sha: str | None,
) -> bool:
    if old_sub.empty or len(old_sub) != len(cond_eval_df):
        return False
    if old_ckpt_sha and curr_ckpt_sha and old_ckpt_sha != curr_ckpt_sha:
        return False

    saved_rules = {r.get("name"): r for r in old_seed_proto.get("rules", []) if isinstance(r, dict)}
    if rule.name not in saved_rules or not _rule_matches_dict(rule, saved_rules[rule.name]):
        return False

    if rule.base_router() == "ridge_basic":
        saved_alpha_map = old_seed_proto.get("alpha_by_mode", {})
        if rule.fusion_mode in saved_alpha_map:
            old_alpha = float(saved_alpha_map[rule.fusion_mode].get("alpha_g0", np.nan))
        else:
            old_alpha = float(old_seed_proto.get("alpha_g0", np.nan))
        curr_alpha = float(getattr(routers_primary, "alpha_g0", routers_primary.alpha))
        if not np.isfinite(old_alpha) or not np.isclose(old_alpha, curr_alpha, rtol=1e-9, atol=1e-12):
            return False

    # Verify exact per-track alignment and online/cache decision parity.
    aligned_old = old_sub.set_index("track_id").reindex(cond_eval_df["track_id"].to_numpy())
    if aligned_old["prediction"].isna().any():
        return False
    buy_arr, defer_arr, pred_arr = offline_outcomes(rule, cond_eval_df, routers_primary, seed)
    if not np.array_equal(aligned_old["acquire"].to_numpy(dtype=bool), buy_arr):
        return False
    if not np.array_equal(aligned_old["defer"].to_numpy(dtype=bool), defer_arr):
        return False
    if not np.array_equal(aligned_old["prediction"].to_numpy(dtype=np.int64), pred_arr.astype(np.int64)):
        return False
    if not np.array_equal(aligned_old["n_quality"].to_numpy(dtype=np.int64), buy_arr.astype(np.int64)):
        return False
    if not np.array_equal(aligned_old["n_read15"].to_numpy(dtype=np.int64), defer_arr.astype(np.int64)):
        return False
    return True


def collect_online_table2_logs(
    root: Path,
    eval_scores_by_seed: dict[int, pd.DataFrame],
    rules_by_seed: dict[int, list[Rule]],
    routers_by_seed: dict[int, object],
    seed_recovery_info: dict[int, dict],
    cfg: dict,
    device: torch.device,
    old_results=None,
    force_remeasure: bool = False,
) -> pd.DataFrame:
    """Reuse matching Table 2 online logs or selectively re-measure changed/missing policies."""
    root = Path(root)
    old_logs = None if force_remeasure else load_old_online_logs(old_results)
    id_conditions = cfg.get("eval_id_conditions") or dict(CONDITIONS)
    all_logs = []

    for seed in sorted(eval_scores_by_seed):
        eval_df = eval_scores_by_seed[seed]
        rules = [r for r in rules_by_seed[seed] if r.name in TABLE2_POLICIES]
        routers_primary = routers_by_seed[seed]
        rec = seed_recovery_info[seed]
        old_proto = rec.get("old_protocol") or {}
        old_seed_proto = old_proto.get("seeds", {}).get(str(seed), {})
        old_prov = rec.get("old_provenance") or {}
        old_ckpt_sha = old_prov.get("checkpoints", {}).get(str(seed), {}).get("sha256")
        curr_ckpt_sha = rec.get("checkpoint_sha")

        model = None
        online = None

        for cond in id_conditions:
            cond_df = eval_df[eval_df["condition"] == cond].reset_index(drop=True)
            if cond_df.empty:
                continue

            to_measure = []
            for rule in rules:
                reused = False
                if old_logs is not None and not old_logs.empty:
                    old_sub = old_logs[
                        (old_logs["seed"] == int(seed))
                        & (old_logs["condition"] == str(cond))
                        & (old_logs["policy"] == rule.name)
                    ]
                    if _can_reuse_old_policy_rows(
                        old_sub,
                        cond_df,
                        rule,
                        routers_primary,
                        seed,
                        old_seed_proto,
                        old_ckpt_sha,
                        curr_ckpt_sha,
                    ):
                        reused_df = old_sub.copy()
                        reused_df["latency_source"] = "reused_old_log"
                        all_logs.append(reused_df)
                        reused = True
                if not reused:
                    to_measure.append(rule)

            if to_measure:
                if online is None:
                    ckpt_path = rec.get("checkpoint_path")
                    if not ckpt_path or not Path(ckpt_path).is_file():
                        raise FileNotFoundError(
                            f"Cannot re-measure online latency for seed {seed}: missing checkpoint at {ckpt_path}"
                        )
                    state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
                    model = make_model(cfg, False)
                    model.load_state_dict(state["state_dict"], strict=True)
                    model = model.to(device).eval()
                    online = Online(root, model, device, cfg)

                measured_df = evaluate(
                    online,
                    cond_df,
                    {cond: id_conditions[cond]},
                    to_measure,
                    routers_primary,
                    cfg,
                    seed,
                    lambda: None,
                )
                measured_df["latency_source"] = "remeasured_online"
                all_logs.append(measured_df)

    if not all_logs:
        return pd.DataFrame()
    return pd.concat(all_logs, ignore_index=True)


def runtime_metadata(device: torch.device) -> dict:
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "gpu": devices,
        "device": str(device),
        "dtype": "float32",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.version.cuda,
    }
