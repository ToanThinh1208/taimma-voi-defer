"""Build split-safe track pairs from Kaggle Train.csv."""
import hashlib
import hmac
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

PAIR = re.compile(r"(\d+)_(\d+)_(\d+)\.(png|ppm|jpg|jpeg)", re.I)
COLUMNS = ["class_id", "track_id", "frame0", "frame15", "log_roi_area", "split"]
ROI_SOURCE_GT = "train_csv_gt_bbox"
CONDITIONS = {"clean_clean": ("clean", "clean"), "blur_clean": ("gaussian", "clean"),
              "clean_blur": ("clean", "gaussian"), "blur_blur": ("gaussian", "gaussian")}
OOD = {"motion_clean": ("motion", "clean"), "clean_motion": ("clean", "motion")}
ROI_COLS = ["Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]
INNER_ROLES = ("backbone_train", "backbone_val", "dev_fit", "dev_cal")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_root(path):
    path = Path(path)
    if (path / "Train.csv").is_file():
        return path
    matches = sorted(path.rglob("Train.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one Train.csv under {path}, found {len(matches)}")
    return matches[0].parent


def read_manifest_csv(path) -> pd.DataFrame:
    """Read manifest CSV with exact IEEE-754 float64 round-trip precision."""
    major = int(str(pd.__version__).split(".", 1)[0])
    if major >= 3:
        return pd.read_csv(path, dtype={"track_id": str})
    return pd.read_csv(path, dtype={"track_id": str}, float_precision="round_trip")


def manifest(root, cfg, previous=None):
    csv_path = root / "Train.csv"
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    required = ["ClassId", "Path", *ROI_COLS]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"Missing required Train.csv columns: {missing}")
    source = pd.read_csv(csv_path, usecols=required)
    tracks = {}
    for label, name, x1, y1, x2, y2 in source[required].itertuples(index=False, name=None):
        path = Path(name)
        match = PAIR.fullmatch(path.name)
        if not match or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected GTSRB path {name}")
        cls, track, frame = map(int, match.groups()[:3])
        if cls != label or not 0 <= cls < 43 or int(path.parent.name) != cls:
            raise ValueError(f"Conflicting label for {name}")
        if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)) or x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid ROI bounds for {name}: {(x1, y1, x2, y2)}")
        frames = tracks.setdefault((cls, track), {})
        if frame in frames:
            raise ValueError(f"Duplicate frame {name}")
        frames[frame] = (name, float(np.log((x2 - x1) * (y2 - y1))))
    rows = []
    for (cls, track), frames in sorted(tracks.items()):
        if any(i not in frames or not (root / frames[i][0]).is_file() for i in (0, 15)):
            raise ValueError(f"Incomplete pair {(cls, track)}")
        rows.append([cls, f"{cls:05d}_{track:05d}", frames[0][0], frames[15][0], frames[0][1]])
    table = pd.DataFrame(rows, columns=COLUMNS[:-1])
    if previous:
        old = read_manifest_csv(previous)
        key_cols = ["class_id", "track_id", "frame0", "frame15"]
        # Preserve the original order, membership and split, including older subsets.
        checked = old[[*key_cols, "split"]].merge(
            table, on=key_cols, how="left", indicator=True, validate="1:1"
        )
        if not checked["_merge"].eq("both").all() or old.track_id.duplicated().any():
            raise ValueError("Existing manifest conflicts with Train.csv")
        if "log_roi_area" in old.columns:
            if not np.allclose(old["log_roi_area"].astype(float), checked["log_roi_area"].astype(float),
                               rtol=1e-6, atol=1e-9):
                raise ValueError("Existing manifest ROI conflicts with Train.csv")
        table = checked[COLUMNS]
    else:
        table["split"] = "train"
        rng = np.random.default_rng(cfg["split_seed"])
        for cls, group in table.groupby("class_id"):
            ids = rng.permutation(group.index)
            n_fit = max(1, round(len(ids) * cfg["dev_fit_fraction"]))
            n_cal = max(1, round(len(ids) * cfg["dev_cal_fraction"]))
            n_eval = max(1, round(len(ids) * cfg["eval_fraction"]))
            if n_fit + n_cal + n_eval >= len(ids):
                raise ValueError(f"Too few tracks in class {cls} for requested split")
            table.loc[ids[:n_fit], "split"] = "dev_fit"
            table.loc[ids[n_fit:n_fit + n_cal], "split"] = "dev_cal"
            table.loc[ids[n_fit + n_cal:n_fit + n_cal + n_eval], "split"] = "eval"
    if set(table.split) != {"train", "dev_fit", "dev_cal", "eval"} or table.track_id.duplicated().any():
        raise ValueError("Expected disjoint train/dev_fit/dev_cal/eval tracks")
    return table.reset_index(drop=True)


def extract_row_bbox(row, frame: int) -> tuple[float, float, float, float] | None:
    """Extract (x1, y1, x2, y2) bbox for a given frame index from a dict, Series, or namedtuple."""
    prefix = f"f{int(frame)}_"
    cols = (f"{prefix}x1", f"{prefix}y1", f"{prefix}x2", f"{prefix}y2")
    vals = []
    if isinstance(row, dict):
        for col in cols:
            if col not in row:
                return None
            vals.append(row[col])
    else:
        for col in cols:
            if not hasattr(row, col):
                return None
            vals.append(getattr(row, col))
    try:
        x1, y1, x2, y2 = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def read_image(path, corruption, cfg, bbox=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
        if bbox is not None and cfg.get("crop", "full_frame") == "bbox":
            x1, y1, x2, y2 = [float(v) for v in bbox]
            w_img, h_img = im.size
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            pad = float(cfg.get("bbox_pad_ratio", 0.0))
            cx1 = max(0, int(np.floor(x1 - pad * bw)))
            cy1 = max(0, int(np.floor(y1 - pad * bh)))
            cx2 = min(w_img, int(np.ceil(x2 + pad * bw)))
            cy2 = min(h_img, int(np.ceil(y2 + pad * bh)))
            if cx2 <= cx1:
                if cx1 < w_img:
                    cx2 = min(w_img, cx1 + 1)
                else:
                    cx1 = max(0, w_img - 1)
                    cx2 = w_img
            if cy2 <= cy1:
                if cy1 < h_img:
                    cy2 = min(h_img, cy1 + 1)
                else:
                    cy1 = max(0, h_img - 1)
                    cy2 = h_img
            im = im.crop((cx1, cy1, cx2, cy2))
        im = im.resize((cfg["image_size"],) * 2, Image.Resampling.BILINEAR)
    if corruption == "gaussian":
        return im.filter(ImageFilter.GaussianBlur(cfg["gaussian_radius"]))
    if corruption == "motion":
        width = cfg["motion_width"]
        pixels = np.asarray(im)
        pad = width // 2
        padded = np.pad(pixels, ((0, 0), (pad, pad), (0, 0)), mode="edge")
        return Image.fromarray(np.rint(sum(padded[:, i:i+im.width].astype(np.float32)
                                           for i in range(width)) / width).astype(np.uint8))
    if corruption != "clean":
        raise ValueError(corruption)
    return im


def _box_mean(arr, window):
    """Exact O(H*W) edge-padded box mean via 2D integral image."""
    pad_lo = window // 2
    pad_hi = window - 1 - pad_lo
    padded = np.pad(arr, ((pad_lo, pad_hi), (pad_lo, pad_hi)), mode="edge").astype(np.float64)
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    h, w = arr.shape
    box_sum = (integral[window:window + h, window:window + w]
               - integral[:h, window:window + w]
               - integral[window:window + h, :w]
               + integral[:h, :w])
    return box_sum / (window * window)


def quality(im, log_roi_area, window=7):
    """Paid only after acquire: log ROI area, Laplacian variance, local contrast."""
    y = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    p = np.pad(y, 1, mode="edge")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    laplacian_var = float(np.var(lap, dtype=np.float64))
    mean = _box_mean(y, window)
    mean_sq = _box_mean(y * y, window)
    local_contrast = float(np.sqrt(np.maximum(0.0, mean_sq - mean * mean)).mean())
    return np.array([float(log_roi_area), laplacian_var, local_contrast], dtype=np.float64)


def pixel_content_hash(path: Path, bbox=None) -> tuple[str, int, int]:
    """Hash raw decoded RGB pixel bytes (optionally cropped to bbox) and return full-frame (W, H)."""
    with Image.open(path) as src:
        w, h = src.size
        im = src.convert("RGB")
        if bbox is not None:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            cx1 = max(0, min(w - 1, int(np.floor(x1)))) if w > 0 else 0
            cy1 = max(0, min(h - 1, int(np.floor(y1)))) if h > 0 else 0
            cx2 = max(cx1 + 1, min(w, int(np.ceil(x2)))) if w > 0 else 0
            cy2 = max(cy1 + 1, min(h, int(np.ceil(y2)))) if h > 0 else 0
            im = im.crop((cx1, cy1, cx2, cy2))
        cw, ch = im.size
        h_obj = hashlib.sha256(f"{cw}x{ch}:".encode("utf-8"))
        h_obj.update(im.tobytes())
    return h_obj.hexdigest(), int(w), int(h)


def anonymous_tie_key(track_id: str, seed: int) -> str:
    """Deterministic label-, order-, and score-independent 16-hex tie-break key per track."""
    return hmac.new(
        str(seed).encode("utf-8"),
        str(track_id).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def roi_crop_correlation(df: pd.DataFrame, subset_name: str) -> dict:
    """Compute Pearson and Spearman correlations between log_roi_area and log_crop_area."""
    n = int(len(df))
    if n < 2 or "log_roi_area" not in df.columns or "log_crop_area" not in df.columns:
        return {"subset": subset_name, "n": n, "pearson_r": None, "spearman_r": None}
    roi = pd.to_numeric(df["log_roi_area"], errors="coerce")
    crop = pd.to_numeric(df["log_crop_area"], errors="coerce")
    valid = roi.notna() & crop.notna()
    roi_v = roi[valid]
    crop_v = crop[valid]
    if len(roi_v) < 2 or roi_v.nunique() < 2 or crop_v.nunique() < 2:
        return {"subset": subset_name, "n": int(len(roi_v)), "pearson_r": None, "spearman_r": None}
    pearson_r = float(roi_v.corr(crop_v, method="pearson"))
    spearman_r = float(roi_v.corr(crop_v, method="spearman"))
    return {
        "subset": subset_name,
        "n": int(len(roi_v)),
        "pearson_r": pearson_r if np.isfinite(pearson_r) else None,
        "spearman_r": spearman_r if np.isfinite(spearman_r) else None,
    }


def _build_inventory_outputs(
    kept_df: pd.DataFrame,
    exclusions: list[dict],
    scan_meta: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    excl_cols = ["track_id", "class_id", "reason", "category", "detail"]
    exclusions_df = pd.DataFrame(exclusions, columns=excl_cols)

    raw_class_tracks = scan_meta["raw_class_tracks"]
    valid_class_counts = kept_df.groupby("class_id")["track_id"].nunique().to_dict() if not kept_df.empty else {}
    all_classes = sorted(set(raw_class_tracks) | set(valid_class_counts))
    cls_rows = []
    for cls in all_classes:
        raw_n = len(raw_class_tracks.get(cls, set()))
        val_n = int(valid_class_counts.get(cls, 0))
        cls_rows.append({
            "class_id": int(cls),
            "raw_tracks": int(raw_n),
            "valid_tracks": val_n,
            "excluded_tracks": int(max(0, raw_n - val_n)),
        })
    class_counts_df = pd.DataFrame(cls_rows, columns=["class_id", "raw_tracks", "valid_tracks", "excluded_tracks"])

    by_category = exclusions_df["category"].value_counts().to_dict() if not exclusions_df.empty else {}
    by_reason = exclusions_df["reason"].value_counts().to_dict() if not exclusions_df.empty else {}
    summary = {
        "train_csv_rows": int(scan_meta["train_csv_rows"]),
        "train_csv_sha256": str(scan_meta["train_csv_sha256"]),
        "raw_unique_tracks": int(sum(len(v) for v in raw_class_tracks.values())),
        "valid_tracks": int(len(kept_df)),
        "excluded_events": int(len(exclusions_df)),
        "excluded_by_category": {str(k): int(v) for k, v in sorted(by_category.items())},
        "excluded_by_reason": {str(k): int(v) for k, v in sorted(by_reason.items())},
        "roi_crop_corr_all_valid": roi_crop_correlation(kept_df, "all_valid"),
    }
    return kept_df.reset_index(drop=True), exclusions_df.reset_index(drop=True), class_counts_df, summary


def scan_tracks_pre_dedup(root: Path, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Scan all Train.csv tracks and compute pixel hashes BEFORE image deduplication."""
    del cfg  # Reserved for future preprocessing checks; inventory inspects raw CSV/images.
    root = Path(root)
    csv_path = root / "Train.csv"
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    required = ["ClassId", "Path", *ROI_COLS]
    missing_cols = [c for c in required if c not in header]
    if missing_cols:
        raise ValueError(f"Missing required Train.csv columns: {missing_cols}")

    source = pd.read_csv(csv_path, usecols=required)
    raw_tracks: dict[tuple[int, int], dict] = {}
    exclusions: list[dict] = []
    raw_class_tracks: dict[int, set[str]] = {}

    for row_idx, (label, name, x1, y1, x2, y2) in enumerate(source[required].itertuples(index=False, name=None)):
        name_str = str(name)
        path = Path(name_str)
        match = PAIR.fullmatch(path.name)
        if not match or path.is_absolute() or ".." in path.parts:
            exclusions.append({
                "track_id": f"row_{row_idx}",
                "class_id": int(label) if np.isfinite(label) else -1,
                "reason": "invalid_path",
                "category": "identity_conflict",
                "detail": name_str,
            })
            continue

        cls, track, frame = map(int, match.groups()[:3])
        tid = f"{cls:05d}_{track:05d}"
        if 0 <= cls < 43:
            raw_class_tracks.setdefault(cls, set()).add(tid)

        if not (0 <= cls < 43):
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "invalid_class_id",
                "category": "identity_conflict",
                "detail": name_str,
            })
            raw_tracks.setdefault((cls, track), {"bad": []})["bad"].append("invalid_class_id")
            continue

        try:
            parent_cls = int(path.parent.name)
        except ValueError:
            parent_cls = -1

        if cls != int(label) or parent_cls != cls:
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "label_mismatch" if cls != int(label) else "parent_dir_mismatch",
                "category": "identity_conflict",
                "detail": f"label={label}, path={name_str}",
            })
            raw_tracks.setdefault((cls, track), {"bad": []})["bad"].append("identity_conflict")
            continue

        if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)) or x2 <= x1 or y2 <= y1:
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "invalid_roi",
                "category": "invalid_roi",
                "detail": f"frame={frame}, box=({x1},{y1},{x2},{y2})",
            })
            raw_tracks.setdefault((cls, track), {"bad": []})["bad"].append("invalid_roi")
            continue

        entry = raw_tracks.setdefault((cls, track), {"frames": {}, "bad": []})
        frames = entry.setdefault("frames", {})
        if frame in frames:
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "duplicate_frame_in_csv",
                "category": "identity_conflict",
                "detail": name_str,
            })
            entry["bad"].append("duplicate_frame_in_csv")
            continue
        frames[frame] = (name_str, float(np.log((x2 - x1) * (y2 - y1))))

    candidate_rows = []
    for (cls, track), entry in sorted(raw_tracks.items()):
        tid = f"{cls:05d}_{track:05d}"
        if entry.get("bad"):
            continue
        frames = entry.get("frames", {})
        if 0 not in frames or 15 not in frames:
            missing_reason = "missing_frame0_csv" if 0 not in frames else "missing_frame15_csv"
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": missing_reason,
                "category": "missing_pair",
                "detail": f"present_frames={sorted(frames.keys())}",
            })
            continue
        f0_rel, log_roi_0 = frames[0]
        f15_rel, _ = frames[15]
        p0 = root / f0_rel
        p15 = root / f15_rel
        if not p0.is_file() or not p15.is_file():
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "missing_frame0_file" if not p0.is_file() else "missing_frame15_file",
                "category": "missing_pair",
                "detail": f"{f0_rel} | {f15_rel}",
            })
            continue
        try:
            sha0, w0, h0 = pixel_content_hash(p0)
            sha15, _, _ = pixel_content_hash(p15)
        except Exception as exc:
            exclusions.append({
                "track_id": tid,
                "class_id": cls,
                "reason": "unreadable_image",
                "category": "missing_pair",
                "detail": str(exc),
            })
            continue
        candidate_rows.append({
            "class_id": int(cls),
            "track_id": tid,
            "frame0": f0_rel,
            "frame15": f15_rel,
            "log_roi_area": float(log_roi_0),
            "roi_source": ROI_SOURCE_GT,
            "frame0_width": int(w0),
            "frame0_height": int(h0),
            "log_crop_area": float(np.log(float(w0) * float(h0))),
            "frame0_pixel_sha": sha0,
            "frame15_pixel_sha": sha15,
        })

    valid_cols = [
        "class_id", "track_id", "frame0", "frame15", "log_roi_area", "roi_source",
        "frame0_width", "frame0_height", "log_crop_area", "frame0_pixel_sha", "frame15_pixel_sha",
    ]
    pre_dedup_df = pd.DataFrame(candidate_rows, columns=valid_cols)
    excl_cols = ["track_id", "class_id", "reason", "category", "detail"]
    pre_exclusions_df = pd.DataFrame(exclusions, columns=excl_cols)
    scan_meta = {
        "train_csv_rows": int(len(source)),
        "train_csv_sha256": file_hash(csv_path),
        "raw_class_tracks": raw_class_tracks,
    }
    return pre_dedup_df.reset_index(drop=True), pre_exclusions_df.reset_index(drop=True), scan_meta


def inventory_tracks(root: Path, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Inventory all tracks in Train.csv without aborting on missing/invalid entries.

    Returns (valid_df, exclusions_df, class_counts_df, summary_dict).
    """
    pre_dedup_df, pre_excl_df, scan_meta = scan_tracks_pre_dedup(root, cfg)
    exclusions = pre_excl_df.to_dict("records")

    # Deduplicate image pixel content across tracks in deterministic track_id order.
    seen_pixel_hashes: dict[str, str] = {}
    kept_rows = []
    for row in pre_dedup_df.to_dict("records"):
        dup_of = seen_pixel_hashes.get(row["frame0_pixel_sha"]) or seen_pixel_hashes.get(row["frame15_pixel_sha"])
        if dup_of is not None:
            exclusions.append({
                "track_id": row["track_id"],
                "class_id": row["class_id"],
                "reason": "duplicate_image_content",
                "category": "duplicate_image_content",
                "detail": f"duplicates={dup_of}",
            })
            continue
        seen_pixel_hashes[row["frame0_pixel_sha"]] = row["track_id"]
        seen_pixel_hashes[row["frame15_pixel_sha"]] = row["track_id"]
        kept_rows.append(row)

    kept_df = pd.DataFrame(kept_rows, columns=pre_dedup_df.columns)
    return _build_inventory_outputs(kept_df, exclusions, scan_meta)


def identify_pilot_tracks(
    root: Path,
    cfg: dict,
    pilot_manifest_path=None,
    expected_pilot_sha: str | None = None,
    expected_pilot_count: int = 261,
    pre_dedup_df: pd.DataFrame | None = None,
    old_results_dir=None,
    require_expected_count: bool = False,
    allow_seed_reconstruction: bool = False,
) -> dict:
    """Identify and strictly verify the historical pilot split=eval track IDs."""
    root = Path(root)
    pilot_ids: list[str] = []
    source_tag = "none"
    status_tag = "unverified_missing_pilot_list"
    manifest_path_str: str | None = None
    verified_flag = False
    warning_msg: str | None = None
    anchor_sources: list[str] = []

    if pilot_manifest_path:
        p_path = Path(pilot_manifest_path)
        if not p_path.is_file():
            raise FileNotFoundError(f"Historical pilot manifest not found: {p_path}")
        old_df = read_manifest_csv(p_path)
        if "split" not in old_df.columns or "track_id" not in old_df.columns:
            raise ValueError(f"Historical manifest {p_path} must contain 'track_id' and 'split' columns")
        if old_df["track_id"].duplicated().any():
            raise ValueError(f"Duplicate track_id in historical pilot manifest {p_path}")
        eval_df = old_df[old_df["split"].astype(str) == "eval"].copy()
        if len(eval_df) == 0:
            raise ValueError(f"Historical pilot manifest {p_path} contains 0 split=eval tracks")
        pilot_ids = sorted(eval_df["track_id"].astype(str).tolist())
        if require_expected_count and len(pilot_ids) != int(expected_pilot_count):
            raise ValueError(
                f"Expected exactly {int(expected_pilot_count)} unique pilot eval tracks in {p_path}, "
                f"got {len(pilot_ids)}"
            )
        pilot_sha = digest(pilot_ids)
        has_trusted_anchor = False
        if expected_pilot_sha:
            if pilot_sha != expected_pilot_sha:
                raise ValueError(
                    f"Historical pilot manifest checksum mismatch: got {pilot_sha}, expected {expected_pilot_sha}"
                )
            has_trusted_anchor = True
            anchor_sources.append("expected_pilot_sha")

        if old_results_dir is not None:
            old_dir = Path(old_results_dir)
            prov_p = old_dir / "provenance.json"
            old_man_p = old_dir / "manifest.csv"
            if not (prov_p.is_file() and old_man_p.is_file()):
                raise ValueError(
                    f"Historical old_results directory {old_dir} must contain provenance.json and manifest.csv"
                )
            old_prov = json.loads(prov_p.read_text(encoding="utf-8"))
            if not old_prov.get("manifest_sha"):
                raise ValueError(f"Historical provenance {prov_p} is missing manifest_sha")
            ref_df = read_manifest_csv(old_man_p)
            if not set(COLUMNS).issubset(ref_df.columns):
                raise ValueError(f"Historical manifest {old_man_p} is missing required columns {COLUMNS}")
            if ref_df["track_id"].duplicated().any():
                raise ValueError(f"Duplicate track_id in historical manifest {old_man_p}")
            if digest(ref_df[COLUMNS].to_dict("records")) != old_prov["manifest_sha"]:
                raise ValueError(
                    f"Historical manifest {old_man_p} does not match {prov_p} manifest_sha"
                )
            ref_ids = sorted(ref_df[ref_df["split"].astype(str) == "eval"]["track_id"].astype(str).tolist())
            if ref_ids != pilot_ids:
                raise ValueError(f"Pilot eval IDs in {p_path} differ from {old_man_p}")
            if set(COLUMNS).issubset(old_df.columns) and p_path.resolve() != old_man_p.resolve():
                if len(old_df) != len(ref_df) or set(old_df["track_id"].astype(str)) != set(ref_df["track_id"].astype(str)):
                    raise ValueError(f"Historical pilot manifest {p_path} membership differs from {old_man_p}")
                old_aligned = old_df.set_index("track_id").reindex(ref_df["track_id"].astype(str))
                for col in ("class_id", "frame0", "frame15", "split"):
                    if not old_aligned[col].astype(str).reset_index(drop=True).equals(
                        ref_df[col].astype(str).reset_index(drop=True)
                    ):
                        raise ValueError(f"Historical pilot manifest {p_path} column {col} differs from {old_man_p}")
                if not np.allclose(
                    old_aligned["log_roi_area"].astype(float).to_numpy(),
                    ref_df["log_roi_area"].astype(float).to_numpy(),
                    rtol=1e-9,
                    atol=1e-12,
                ):
                    raise ValueError(f"Historical pilot manifest {p_path} log_roi_area differs from {old_man_p}")
            has_trusted_anchor = True
            anchor_sources.append("historical_run_provenance")

        if pre_dedup_df is not None:
            pre_idx = pre_dedup_df.set_index("track_id")
            missing_in_inv = [tid for tid in pilot_ids if tid not in pre_idx.index]
            if missing_in_inv:
                raise ValueError(
                    f"Historical pilot manifest contains {len(missing_in_inv)} track(s) absent from Train.csv "
                    f"(e.g. {missing_in_inv[:3]})"
                )
            for row in eval_df.itertuples(index=False):
                tid = str(row.track_id)
                inv_row = pre_idx.loc[tid]
                if hasattr(row, "class_id") and int(row.class_id) != int(inv_row["class_id"]):
                    raise ValueError(f"Pilot track {tid} class_id mismatch with Train.csv")
                if hasattr(row, "frame0") and str(row.frame0) != str(inv_row["frame0"]):
                    raise ValueError(f"Pilot track {tid} frame0 path mismatch with Train.csv")
                if hasattr(row, "frame15") and str(row.frame15) != str(inv_row["frame15"]):
                    raise ValueError(f"Pilot track {tid} frame15 path mismatch with Train.csv")

        source_tag = "historical_manifest"
        manifest_path_str = str(p_path)
        if has_trusted_anchor:
            verified_flag = True
            status_tag = "verified_historical_manifest"
            warning_msg = None
        else:
            verified_flag = False
            status_tag = "unverified_manifest_without_trusted_anchor"
            warning_msg = (
                "Pilot manifest supplied without expected_pilot_sha or verified old_results provenance.json; "
                "cannot mark verified for full mode."
            )

    elif expected_pilot_sha or allow_seed_reconstruction:
        legacy_cfg = {
            "split_seed": int(cfg.get("split_seed", 17)),
            "dev_fit_fraction": float(cfg.get("dev_fit_fraction", 0.15)),
            "dev_cal_fraction": float(cfg.get("dev_cal_fraction", 0.15)),
            "eval_fraction": float(cfg.get("eval_fraction", 0.20)),
        }
        reconstructed = manifest(root, legacy_cfg, previous=None)
        pilot_ids = sorted(reconstructed[reconstructed["split"].eq("eval")]["track_id"].astype(str).tolist())
        if len(pilot_ids) == 0:
            raise ValueError("Reconstructed historical manifest contains 0 split=eval tracks")
        if require_expected_count and len(pilot_ids) != int(expected_pilot_count):
            raise ValueError(
                f"Expected exactly {int(expected_pilot_count)} unique reconstructed pilot tracks, got {len(pilot_ids)}"
            )
        pilot_sha = digest(pilot_ids)
        if expected_pilot_sha:
            if pilot_sha != expected_pilot_sha:
                raise ValueError(
                    "Reconstructed historical split=eval checksum does not match expected_pilot_sha: "
                    f"got {pilot_sha}, expected {expected_pilot_sha}"
                )
            source_tag = "reconstructed_and_verified"
            status_tag = "verified_reconstructed"
            verified_flag = True
            anchor_sources.append("expected_pilot_sha")
        else:
            source_tag = "reconstructed_legacy_seed"
            status_tag = "reconstructed_from_legacy_seed"
            verified_flag = False
            anchor_sources.append(f"legacy_seed_{legacy_cfg['split_seed']}")
            warning_msg = (
                "Pilot eval tracks reconstructed deterministically from legacy split_seed without external "
                "old_results/expected_pilot_sha anchor."
            )

    else:
        return {
            "verified": False,
            "source": "none",
            "status": "unverified_missing_pilot_list",
            "anchor_sources": [],
            "manifest_path": None,
            "legacy_split_seed": int(cfg.get("split_seed", 17)),
            "pilot_ids": [],
            "pilot_pixel_hashes": [],
            "pilot_inventory_records": [],
            "n_pilot": 0,
            "pilot_ids_sha": None,
            "matches_expected_count": False,
            "warning": (
                "Missing historical pilot manifest or verified checksum; cannot silently re-select 261 tracks. "
                "Full mode requires verified historical pilot exclusion list."
            ),
        }

    pilot_pixel_hashes: list[str] = []
    pilot_inventory_records: list[dict] = []
    if pre_dedup_df is not None and not pre_dedup_df.empty:
        pre_pilot = pre_dedup_df[pre_dedup_df["track_id"].astype(str).isin(set(pilot_ids))].sort_values("track_id")
        if len(pre_pilot) != len(pilot_ids):
            missing = sorted(set(pilot_ids) - set(pre_pilot["track_id"].astype(str)))
            raise ValueError(f"Pilot tracks missing from pre-dedup inventory: {missing[:5]}")
        pilot_pixel_hashes = sorted(
            set(pre_pilot["frame0_pixel_sha"].tolist()) | set(pre_pilot["frame15_pixel_sha"].tolist())
        )
        for r in pre_pilot.itertuples(index=False):
            pilot_inventory_records.append({
                "track_id": str(r.track_id),
                "class_id": int(r.class_id),
                "frame0": str(r.frame0),
                "frame15": str(r.frame15),
                "frame0_pixel_sha": str(r.frame0_pixel_sha),
                "frame15_pixel_sha": str(r.frame15_pixel_sha),
                "in_pre_dedup_inventory": True,
                "source": source_tag,
            })

    return {
        "verified": bool(verified_flag),
        "source": source_tag,
        "status": status_tag,
        "anchor_sources": anchor_sources,
        "manifest_path": manifest_path_str,
        "legacy_split_seed": int(cfg.get("split_seed", 17)),
        "pilot_ids": pilot_ids,
        "pilot_pixel_hashes": pilot_pixel_hashes,
        "pilot_inventory_records": pilot_inventory_records,
        "n_pilot": int(len(pilot_ids)),
        "pilot_ids_sha": digest(pilot_ids),
        "matches_expected_count": bool(len(pilot_ids) == int(expected_pilot_count)),
        "warning": warning_msg,
    }


def compare_pilot_ids_with_legacy_seed(root: Path, cfg: dict, pilot_info: dict) -> tuple[pd.DataFrame, dict]:
    """Compare active pilot IDs against deterministic reconstruction from legacy split_seed."""
    legacy_seed = int(pilot_info.get("legacy_split_seed", cfg.get("split_seed", 17)))
    active_ids = sorted(str(t) for t in pilot_info.get("pilot_ids", []))
    active_set = set(active_ids)

    legacy_cfg = {
        "split_seed": legacy_seed,
        "dev_fit_fraction": float(cfg.get("dev_fit_fraction", 0.15)),
        "dev_cal_fraction": float(cfg.get("dev_cal_fraction", 0.15)),
        "eval_fraction": float(cfg.get("eval_fraction", 0.20)),
    }
    try:
        reconstructed = manifest(Path(root), legacy_cfg, previous=None)
        legacy_ids = sorted(reconstructed[reconstructed["split"].eq("eval")]["track_id"].astype(str).tolist())
        recon_error = None
    except Exception as exc:
        legacy_ids = []
        recon_error = str(exc)

    legacy_set = set(legacy_ids)
    only_active = sorted(active_set - legacy_set)
    only_legacy = sorted(legacy_set - active_set)
    diff_rows = [
        {"track_id": tid, "presence": "historical_only"} for tid in only_active
    ] + [
        {"track_id": tid, "presence": "legacy_seed_only"} for tid in only_legacy
    ]
    diff_df = pd.DataFrame(diff_rows, columns=["track_id", "presence"])
    stats = {
        "legacy_split_seed": int(legacy_seed),
        "pilot_source": str(pilot_info.get("source", "none")),
        "pilot_status": str(pilot_info.get("status", "unknown")),
        "pilot_ids_sha": pilot_info.get("pilot_ids_sha"),
        "n_active_pilot": int(len(active_ids)),
        "n_legacy_reconstructed": int(len(legacy_ids)),
        "legacy_ids_sha": digest(legacy_ids) if legacy_ids else None,
        "n_shared": int(len(active_set & legacy_set)),
        "n_historical_only": int(len(only_active)),
        "n_legacy_only": int(len(only_legacy)),
        "exact_match_with_legacy_seed": bool(recon_error is None and active_set == legacy_set),
        "reconstruction_error": recon_error,
    }
    return diff_df, stats


def _assign_inner_roles(n_items: int, rng: np.random.Generator, cfg: dict) -> list[str]:
    """Assign inner roles on the non-test 2 folds (~70/15/15 for backbone/dev_fit/dev_cal)."""
    if n_items <= 0:
        return []
    if n_items == 1:
        return ["backbone_train"]
    if n_items == 2:
        return ["backbone_train", "backbone_val"]
    if n_items == 3:
        return ["backbone_train", "backbone_val", "dev_fit"]
    if n_items == 4:
        return ["backbone_train", "backbone_val", "dev_fit", "dev_cal"]

    p_cfg = cfg.get("proposal", cfg)
    fit_frac = float(p_cfg.get("inner_dev_fit_fraction", 0.15))
    cal_frac = float(p_cfg.get("inner_dev_cal_fraction", 0.15))
    val_frac = float(p_cfg.get("train_val_fraction", 0.15))

    n_fit = max(1, round(n_items * fit_frac))
    n_cal = max(1, round(n_items * cal_frac))
    while n_items - n_fit - n_cal < 2:
        if n_cal > 1:
            n_cal -= 1
        elif n_fit > 1:
            n_fit -= 1
        else:
            break
    n_bb = n_items - n_fit - n_cal
    n_val = min(n_bb - 1, max(1, round(n_bb * val_frac)))
    n_train = n_bb - n_val
    roles = (
        ["backbone_train"] * n_train
        + ["backbone_val"] * n_val
        + ["dev_fit"] * n_fit
        + ["dev_cal"] * n_cal
    )
    perm_roles = np.asarray(roles, dtype=object)
    # Caller already permutes track IDs; keep role slice deterministic per track permutation.
    del rng
    return perm_roles.tolist()


def _build_frame_cluster_ids(df: pd.DataFrame) -> np.ndarray:
    """Group tracks sharing any frame0 or frame15 image path via Union-Find."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=object)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    path_owner: dict[str, int] = {}
    for idx, (f0, f15) in enumerate(zip(df["frame0"].astype(str), df["frame15"].astype(str))):
        for p in (f0, f15):
            prev = path_owner.get(p)
            if prev is None:
                path_owner[p] = idx
            else:
                _union(prev, idx)

    return np.asarray([f"fc_{_find(i):06d}" for i in range(n)], dtype=object)


def _resolve_group_keys(df: pd.DataFrame, group_by: str) -> tuple[np.ndarray, str]:
    """Resolve group keys for clip, frame_cluster, or track splitting."""
    mode = str(group_by or "track")
    if mode == "clip":
        if "origin_file" in df.columns and df["origin_file"].notna().all():
            vals = df["origin_file"].astype(str).to_numpy()
            if len(set(vals)) >= 2:
                return vals, "clip"
        mode = "frame_cluster"
    if mode == "frame_cluster":
        return _build_frame_cluster_ids(df), "frame_cluster"
    return df["track_id"].astype(str).to_numpy(), "track"


def _assign_grouped_outer_folds(
    pool: pd.DataFrame,
    group_by: str,
    outer_folds: int,
    split_seed: int,
) -> tuple[np.ndarray, str]:
    """Assign stratified outer folds keeping entire clips or frame-clusters together."""
    keys, eff_mode = _resolve_group_keys(pool, group_by)
    unique_keys = sorted(set(keys.tolist()))
    if len(unique_keys) < outer_folds and eff_mode == "clip":
        keys, eff_mode = _resolve_group_keys(pool, "frame_cluster")
        unique_keys = sorted(set(keys.tolist()))
    if len(unique_keys) < outer_folds and eff_mode != "track":
        keys, eff_mode = _resolve_group_keys(pool, "track")
        unique_keys = sorted(set(keys.tolist()))
    if len(unique_keys) < outer_folds:
        raise ValueError(f"Need at least {outer_folds} unique groups for outer CV, got {len(unique_keys)}")

    has_lighting = "lighting_condition" in pool.columns and pool["lighting_condition"].nunique() > 1
    rng = np.random.default_rng(int(split_seed))
    key_to_indices: dict[str, list[int]] = {}
    for idx, k in enumerate(keys):
        key_to_indices.setdefault(str(k), []).append(idx)

    # Shuffle deterministically first, then sort descending by group size for greedy balanced assignment.
    perm_keys = [unique_keys[i] for i in rng.permutation(len(unique_keys))]
    ordered_keys = sorted(perm_keys, key=lambda k: -len(key_to_indices[k]))

    strata_col = [
        (str(pool.iloc[i]["lighting_condition"]) if has_lighting else "all", int(pool.iloc[i]["class_id"]))
        for i in range(len(pool))
    ]
    total_strata: dict[tuple[str, int], int] = {}
    for st in strata_col:
        total_strata[st] = total_strata.get(st, 0) + 1
    target_total = len(pool) / float(outer_folds)

    fold_sizes = np.zeros(outer_folds, dtype=np.float64)
    fold_strata = [{} for _ in range(outer_folds)]
    outer_fold = np.empty(len(pool), dtype=np.int64)

    for g_key in ordered_keys:
        idxs = key_to_indices[g_key]
        g_size = len(idxs)
        g_strata: dict[tuple[str, int], int] = {}
        for idx in idxs:
            st = strata_col[idx]
            g_strata[st] = g_strata.get(st, 0) + 1

        best_score = None
        best_f = 0
        for f in range(outer_folds):
            # Penalize imbalance in (lighting, class) strata and overall fold size.
            strata_pen = 0.0
            for st, cnt in g_strata.items():
                cur = fold_strata[f].get(st, 0)
                tgt = total_strata[st] / float(outer_folds)
                strata_pen += ((cur + cnt) - tgt) ** 2 - (cur - tgt) ** 2
            size_pen = ((fold_sizes[f] + g_size) - target_total) ** 2 - (fold_sizes[f] - target_total) ** 2
            # Give primary weight to strata balance while keeping total fold sizes well balanced.
            score = (strata_pen + 0.25 * size_pen, fold_sizes[f], int(f))
            if best_score is None or score < best_score:
                best_score = score
                best_f = f

        for idx in idxs:
            outer_fold[idx] = best_f
        fold_sizes[best_f] += g_size
        for st, cnt in g_strata.items():
            fold_strata[best_f][st] = fold_strata[best_f].get(st, 0) + cnt

    return outer_fold, eff_mode


def _assign_grouped_inner_roles(
    non_test: pd.DataFrame,
    group_by: str,
    cfg: dict,
    rng: np.random.Generator,
) -> dict[int, str]:
    """Assign inner roles on non-test tracks keeping frame-clusters disjoint across roles."""
    keys, eff_mode = _resolve_group_keys(non_test, group_by)
    if len(set(keys.tolist())) < 4 and eff_mode != "track":
        keys = non_test["track_id"].astype(str).to_numpy()

    p_cfg = cfg.get("proposal", cfg)
    fit_frac = float(p_cfg.get("inner_dev_fit_fraction", 0.15))
    cal_frac = float(p_cfg.get("inner_dev_cal_fraction", 0.15))
    val_frac = float(p_cfg.get("train_val_fraction", 0.15))
    bb_frac = max(0.1, 1.0 - fit_frac - cal_frac)
    target_fracs = {
        "backbone_train": bb_frac * (1.0 - val_frac),
        "backbone_val": bb_frac * val_frac,
        "dev_fit": fit_frac,
        "dev_cal": cal_frac,
    }
    n_total = len(non_test)
    target_counts = {r: n_total * target_fracs[r] for r in INNER_ROLES}

    key_to_pos: dict[str, list[int]] = {}
    for pos, k in enumerate(keys):
        key_to_pos.setdefault(str(k), []).append(pos)
    unique_keys = sorted(key_to_pos)
    perm_keys = [unique_keys[i] for i in rng.permutation(len(unique_keys))]

    # Guarantee at least one group in each role first (if >=4 groups), prioritizing backbone_train/val.
    role_counts = {r: 0 for r in INNER_ROLES}
    role_strata_counts = {r: {} for r in INNER_ROLES}
    has_lighting = "lighting_condition" in non_test.columns and non_test["lighting_condition"].nunique() > 1
    total_strata_counts: dict[tuple[str, int], int] = {}
    for p in range(n_total):
        st = (str(non_test.iloc[p]["lighting_condition"]) if has_lighting else "all", int(non_test.iloc[p]["class_id"]))
        total_strata_counts[st] = total_strata_counts.get(st, 0) + 1
    assigned_role: dict[str, str] = {}

    # Sort largest groups first so big frame-clusters cannot skew small dev_fit/dev_cal quotas.
    ordered_keys = sorted(perm_keys, key=lambda k: -len(key_to_pos[k]))
    for idx_g, g_key in enumerate(ordered_keys):
        poss = key_to_pos[g_key]
        g_size = len(poss)
        g_strata: dict[tuple[str, int], int] = {}
        for p in poss:
            st = (str(non_test.iloc[p]["lighting_condition"]) if has_lighting else "all", int(non_test.iloc[p]["class_id"]))
            g_strata[st] = g_strata.get(st, 0) + 1

        if idx_g < len(INNER_ROLES) and len(ordered_keys) >= len(INNER_ROLES):
            empty_roles = [r for r in INNER_ROLES if role_counts[r] == 0]
            cand_roles = empty_roles if empty_roles else list(INNER_ROLES)
        else:
            cand_roles = list(INNER_ROLES)

        best_key = None
        best_r = cand_roles[0]
        for r_name in cand_roles:
            # Encourage class coverage only while role still has capacity below target_counts.
            zero_bonus = 0.0
            if role_counts[r_name] < target_counts[r_name] + max(1.0, 0.25 * g_size):
                for st in g_strata:
                    if role_strata_counts[r_name].get(st, 0) == 0:
                        zero_bonus -= 8.0 if r_name == "backbone_train" else (4.0 if r_name == "backbone_val" else 2.0)
            strata_pen = 0.0
            for st, cnt in g_strata.items():
                cur = role_strata_counts[r_name].get(st, 0)
                tgt = total_strata_counts.get(st, 0) * target_fracs[r_name]
                strata_pen += ((cur + cnt) - tgt) ** 2 - (cur - tgt) ** 2
            size_pen = ((role_counts[r_name] + g_size) - target_counts[r_name]) ** 2 - (
                role_counts[r_name] - target_counts[r_name]
            ) ** 2
            score = (zero_bonus + strata_pen + 1.5 * size_pen, role_counts[r_name] / max(1.0, target_counts[r_name]))
            if best_key is None or score < best_key:
                best_key = score
                best_r = r_name

        assigned_role[g_key] = best_r
        role_counts[best_r] += g_size
        for st, cnt in g_strata.items():
            role_strata_counts[best_r][st] = role_strata_counts[best_r].get(st, 0) + cnt

    out_map: dict[int, str] = {}
    for g_key, poss in key_to_pos.items():
        r_name = assigned_role[g_key]
        for p in poss:
            out_map[int(non_test.index[p])] = r_name
    return out_map


def build_proposal_manifest(
    valid_df: pd.DataFrame,
    pilot_info: dict,
    cfg: dict,
    exclusions_df: pd.DataFrame | None = None,
    pre_dedup_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Exclude historical pilot tracks & their pixel copies before dedup, then lock 3-fold outer splits."""
    p_cfg = cfg.get("proposal", cfg)
    outer_folds = int(p_cfg.get("outer_folds", 3))
    split_seed = int(p_cfg.get("split_seed", p_cfg.get("primary_seed", cfg.get("split_seed", 17))))
    tie_seed = int(p_cfg.get("tie_break_seed", 202604))
    outer_group_by = str(p_cfg.get("outer_split_group_by", "track"))
    inner_group_by = str(p_cfg.get("inner_split_group_by", "track"))

    source_df = pre_dedup_df if pre_dedup_df is not None else valid_df
    excl_rows = [] if exclusions_df is None else exclusions_df.to_dict("records")
    pilot_set = set(str(t) for t in pilot_info.get("pilot_ids", []))
    pilot_rows = source_df[source_df["track_id"].astype(str).isin(pilot_set)].copy()
    pilot_pixel_hashes = (
        set(pilot_rows["frame0_pixel_sha"].tolist())
        | set(pilot_rows["frame15_pixel_sha"].tolist())
        | set(pilot_info.get("pilot_pixel_hashes", []))
    )

    # 1) Exclude pilot tracks & any track sharing an image hash with pilot BEFORE deduplication.
    # 2) Deduplicate remaining non-pilot tracks in deterministic track_id order.
    seen_non_pilot_hashes: dict[str, str] = {}
    kept_rows = []
    for row in source_df.sort_values("track_id").itertuples(index=False):
        tid = str(row.track_id)
        if tid in pilot_set:
            excl_rows.append({
                "track_id": tid,
                "class_id": int(row.class_id),
                "reason": "pilot_excluded",
                "category": "pilot_exclusion",
                "detail": str(pilot_info.get("source", "pilot")),
            })
            continue
        if row.frame0_pixel_sha in pilot_pixel_hashes or row.frame15_pixel_sha in pilot_pixel_hashes:
            excl_rows.append({
                "track_id": tid,
                "class_id": int(row.class_id),
                "reason": "duplicate_of_pilot_image",
                "category": "duplicate_image_content",
                "detail": "pixel hash matches historical pilot track",
            })
            continue
        dup_of = seen_non_pilot_hashes.get(row.frame0_pixel_sha) or seen_non_pilot_hashes.get(row.frame15_pixel_sha)
        if dup_of is not None:
            excl_rows.append({
                "track_id": tid,
                "class_id": int(row.class_id),
                "reason": "duplicate_image_content",
                "category": "duplicate_image_content",
                "detail": f"duplicates={dup_of}",
            })
            continue
        seen_non_pilot_hashes[row.frame0_pixel_sha] = tid
        seen_non_pilot_hashes[row.frame15_pixel_sha] = tid
        kept_rows.append(row._asdict())

    pool = pd.DataFrame(kept_rows, columns=source_df.columns).sort_values("track_id").reset_index(drop=True)
    if pool.empty:
        raise ValueError("Proposal track pool is empty after excluding pilot tracks")

    # Assign unique anonymous tie-break keys independent of class, CSV order, and scores.
    tie_keys = [anonymous_tie_key(tid, tie_seed) for tid in pool["track_id"].astype(str)]
    if len(set(tie_keys)) != len(tie_keys):
        raise AssertionError("Collision in anonymous tie_break_key; increase hash length or change tie_break_seed")
    pool["tie_break_key"] = tie_keys

    # Stratified 3 outer folds (track-level for GTSRB; clip / frame_cluster-level for LISA).
    if outer_group_by == "track":
        rng_outer = np.random.default_rng(split_seed)
        outer_fold = np.empty(len(pool), dtype=np.int64)
        offset = 0
        for _, grp in pool.groupby("class_id", sort=True):
            idxs = rng_outer.permutation(grp.index.to_numpy())
            for i, row_idx in enumerate(idxs):
                outer_fold[row_idx] = (offset + i) % outer_folds
            offset = (offset + len(idxs)) % outer_folds
        outer_group_eff = "track"
    else:
        outer_fold, outer_group_eff = _assign_grouped_outer_folds(pool, outer_group_by, outer_folds, split_seed)
    pool["outer_fold"] = outer_fold

    # Inner roles per outer fold + explicit rare-class exception logging.
    rare_rows = []
    for f in range(outer_folds):
        role_col = f"fold_{f}_role"
        roles = np.full(len(pool), "test", dtype=object)
        non_test = pool[pool["outer_fold"] != f]
        rng_inner = np.random.default_rng(split_seed * 100 + f)
        if inner_group_by == "track":
            for cls_id, grp in non_test.groupby("class_id", sort=True):
                idxs = rng_inner.permutation(grp.index.to_numpy())
                cls_roles = _assign_inner_roles(len(idxs), rng_inner, cfg)
                for row_idx, r_name in zip(idxs, cls_roles):
                    roles[row_idx] = r_name
        else:
            role_map = _assign_grouped_inner_roles(non_test, inner_group_by, cfg, rng_inner)
            for row_idx, r_name in role_map.items():
                roles[row_idx] = r_name

        for cls_id, grp in non_test.groupby("class_id", sort=True):
            cls_roles = [str(roles[i]) for i in grp.index.to_numpy()]
            counts = {r: cls_roles.count(r) for r in INNER_ROLES}
            missing_roles = [r for r, cnt in counts.items() if cnt == 0]
            if missing_roles:
                rare_rows.append({
                    "fold": int(f),
                    "class_id": int(cls_id),
                    "non_test_tracks": int(len(grp)),
                    "backbone_train": counts["backbone_train"],
                    "backbone_val": counts["backbone_val"],
                    "dev_fit": counts["dev_fit"],
                    "dev_cal": counts["dev_cal"],
                    "missing_roles": ",".join(missing_roles),
                })
        pool[role_col] = roles

    # Strict acceptance checks on leakage and disjointness.
    if not set(pool["track_id"].astype(str)).isdisjoint(pilot_set):
        raise AssertionError("Pilot track leaked into proposal pool")
    pool_pixel_hashes = set(pool["frame0_pixel_sha"].tolist()) | set(pool["frame15_pixel_sha"].tolist())
    if len(pool_pixel_hashes & pilot_pixel_hashes) != 0:
        raise AssertionError("Pilot image pixel hash leaked into proposal pool")
    test_counts = sum((pool[f"fold_{f}_role"] == "test").astype(int) for f in range(outer_folds))
    if not np.all(test_counts == 1):
        raise AssertionError("Each proposal track must belong to test in exactly one fold")
    if outer_group_eff == "clip" and "origin_file" in pool.columns:
        seen_clips: dict[str, int] = {}
        for f_val, clip_val in zip(pool["outer_fold"].tolist(), pool["origin_file"].astype(str).tolist()):
            prev_f = seen_clips.get(clip_val)
            if prev_f is not None and prev_f != int(f_val):
                raise AssertionError(f"Clip {clip_val} crossed outer folds {prev_f} and {f_val}")
            seen_clips[clip_val] = int(f_val)
    if outer_group_eff in ("clip", "frame_cluster"):
        seen_outer_paths: dict[str, int] = {}
        for f_val, f0, f15 in zip(pool["outer_fold"].tolist(), pool["frame0"].astype(str), pool["frame15"].astype(str)):
            for p_str in (f0, f15):
                prev_f = seen_outer_paths.get(p_str)
                if prev_f is not None and prev_f != int(f_val):
                    raise AssertionError(f"Full-frame image {p_str} crossed outer folds {prev_f} and {f_val}")
                seen_outer_paths[p_str] = int(f_val)
    for f in range(outer_folds):
        seen_hashes: dict[str, str] = {}
        seen_paths: dict[str, str] = {}
        for role_name in ("test", *INNER_ROLES):
            sub = pool[pool[f"fold_{f}_role"] == role_name]
            for h_val in [*sub["frame0_pixel_sha"].tolist(), *sub["frame15_pixel_sha"].tolist()]:
                prev_role = seen_hashes.get(h_val)
                if prev_role is not None and prev_role != role_name:
                    raise AssertionError(f"Duplicate image content crosses fold {f} roles: {prev_role} vs {role_name}")
                seen_hashes[h_val] = role_name
            if inner_group_by == "frame_cluster":
                for p_str in [*sub["frame0"].astype(str).tolist(), *sub["frame15"].astype(str).tolist()]:
                    prev_role = seen_paths.get(p_str)
                    if prev_role is not None and prev_role != role_name:
                        raise AssertionError(f"Full-frame image {p_str} crosses fold {f} roles: {prev_role} vs {role_name}")
                    seen_paths[p_str] = role_name

    updated_exclusions = pd.DataFrame(excl_rows, columns=["track_id", "class_id", "reason", "category", "detail"])
    rare_df = pd.DataFrame(
        rare_rows,
        columns=["fold", "class_id", "non_test_tracks", *INNER_ROLES, "missing_roles"],
    )
    fold_sizes = {int(f): int((pool["outer_fold"] == f).sum()) for f in range(outer_folds)}
    summary = {
        "n_pool": int(len(pool)),
        "n_pilot_excluded_present": int(len(pilot_rows)),
        "fold_test_sizes": fold_sizes,
        "rare_class_exceptions_count": int(len(rare_df)),
        "split_seed": int(split_seed),
        "tie_break_seed": int(tie_seed),
        "manifest_source": "generated_from_split_seed",
        "roi_crop_corr_pool": roi_crop_correlation(pool, "proposal_pool"),
        "roi_crop_corr_pilot": roi_crop_correlation(pilot_rows, "pilot_eval"),
    }
    if outer_group_by != "track" or inner_group_by != "track":
        summary["outer_split_group_by"] = outer_group_by
        summary["outer_split_group_effective"] = outer_group_eff
        summary["inner_split_group_by"] = inner_group_by
    if "log_roi_area_f15" in pool.columns and pool["log_roi_area_f15"].notna().any():
        ratio = np.exp(
            pd.to_numeric(pool["log_roi_area_f15"], errors="coerce")
            - pd.to_numeric(pool["log_roi_area"], errors="coerce")
        ).dropna()
        if len(ratio) > 0:
            summary["roi_growth_summary"] = {
                "n": int(len(ratio)),
                "median_f15_over_f0_area_ratio": float(np.median(ratio)),
                "mean_f15_over_f0_area_ratio": float(np.mean(ratio)),
                "pct_growing_f15_gt_f0": float(100.0 * np.mean(ratio > 1.0)),
            }
    if "lighting_condition" in pool.columns and pool["lighting_condition"].notna().any():
        summary["lighting_counts"] = {
            str(k): int(v) for k, v in sorted(pool["lighting_condition"].astype(str).value_counts().to_dict().items())
        }
    return pool.reset_index(drop=True), updated_exclusions.reset_index(drop=True), rare_df, summary


def load_and_verify_locked_proposal_manifest(
    locked_manifest_path,
    pre_dedup_df: pd.DataFrame,
    pilot_info: dict,
    cfg: dict,
    exclusions_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load an existing proposal manifest and strictly lock test, backbone_train/val, dev_fit, dev_cal roles."""
    lock_path = Path(locked_manifest_path)
    if not lock_path.is_file():
        raise FileNotFoundError(f"Locked proposal manifest not found: {lock_path}")

    p_cfg = cfg.get("proposal", cfg)
    outer_folds = int(p_cfg.get("outer_folds", 3))
    split_seed = int(p_cfg.get("split_seed", p_cfg.get("primary_seed", cfg.get("split_seed", 17))))
    tie_seed = int(p_cfg.get("tie_break_seed", 202604))

    locked_df = read_manifest_csv(lock_path)
    role_cols = [f"fold_{f}_role" for f in range(outer_folds)]
    required_cols = [
        "class_id", "track_id", "frame0", "frame15", "log_roi_area", "roi_source",
        "frame0_width", "frame0_height", "log_crop_area", "frame0_pixel_sha", "frame15_pixel_sha",
        "tie_break_key", "outer_fold", *role_cols,
    ]
    missing = [c for c in required_cols if c not in locked_df.columns]
    if missing:
        raise ValueError(f"Locked proposal manifest {lock_path} is missing columns: {missing}")
    if locked_df.empty:
        raise ValueError(f"Locked proposal manifest {lock_path} is empty")
    if locked_df["track_id"].duplicated().any():
        raise ValueError(f"Duplicate track_id in locked proposal manifest {lock_path}")
    if locked_df["tie_break_key"].duplicated().any():
        raise ValueError(f"Duplicate tie_break_key in locked proposal manifest {lock_path}")

    inv_idx = pre_dedup_df.set_index("track_id")
    locked_ids = locked_df["track_id"].astype(str).tolist()
    missing_inv = [tid for tid in locked_ids if tid not in inv_idx.index]
    if missing_inv:
        raise ValueError(f"Locked manifest contains tracks missing from Train.csv: {missing_inv[:5]}")

    aligned_inv = inv_idx.reindex(locked_ids).reset_index()
    for col in ("class_id", "frame0", "frame15", "frame0_width", "frame0_height", "frame0_pixel_sha", "frame15_pixel_sha"):
        left = locked_df[col].astype(str).reset_index(drop=True)
        right = aligned_inv[col].astype(str).reset_index(drop=True)
        if col in ("class_id", "frame0_width", "frame0_height"):
            left_num = locked_df[col].astype(int).reset_index(drop=True)
            right_num = aligned_inv[col].astype(int).reset_index(drop=True)
            if not left_num.equals(right_num):
                raise ValueError(f"Locked manifest column {col} mismatches Train.csv inventory")
        elif not left.equals(right):
            raise ValueError(f"Locked manifest column {col} mismatches Train.csv inventory")

    for col in ("log_roi_area", "log_crop_area"):
        if not np.allclose(
            locked_df[col].astype(float).to_numpy(),
            aligned_inv[col].astype(float).to_numpy(),
            rtol=1e-6,
            atol=1e-9,
        ):
            raise ValueError(f"Locked manifest column {col} mismatches Train.csv inventory")

    pilot_set = set(str(t) for t in pilot_info.get("pilot_ids", []))
    pilot_rows = pre_dedup_df[pre_dedup_df["track_id"].astype(str).isin(pilot_set)].copy()
    pilot_pixel_hashes = (
        set(pilot_rows["frame0_pixel_sha"].tolist())
        | set(pilot_rows["frame15_pixel_sha"].tolist())
        | set(pilot_info.get("pilot_pixel_hashes", []))
    )
    pool = locked_df.copy().reset_index(drop=True)
    pool["track_id"] = pool["track_id"].astype(str)
    pool["class_id"] = pool["class_id"].astype(int)
    pool["outer_fold"] = pool["outer_fold"].astype(int)
    pool["tie_break_key"] = pool["tie_break_key"].astype(str)

    if not set(pool["track_id"]).isdisjoint(pilot_set):
        raise AssertionError("Pilot track leaked into locked proposal manifest")
    pool_pixel_hashes = set(pool["frame0_pixel_sha"].tolist()) | set(pool["frame15_pixel_sha"].tolist())
    if len(pool_pixel_hashes & pilot_pixel_hashes) != 0:
        raise AssertionError("Pilot image pixel hash leaked into locked proposal manifest")

    valid_roles = {"test", *INNER_ROLES}
    for f in range(outer_folds):
        r_col = f"fold_{f}_role"
        vals = set(pool[r_col].astype(str))
        if not vals.issubset(valid_roles):
            raise ValueError(f"Locked manifest {r_col} contains invalid roles: {sorted(vals - valid_roles)}")
        if not ((pool[r_col].astype(str) == "test") == (pool["outer_fold"] == f)).all():
            raise ValueError(f"Locked manifest {r_col}=='test' disagrees with outer_fold=={f}")
        seen_hashes: dict[str, str] = {}
        for role_name in ("test", *INNER_ROLES):
            sub = pool[pool[r_col].astype(str) == role_name]
            for h_val in [*sub["frame0_pixel_sha"].tolist(), *sub["frame15_pixel_sha"].tolist()]:
                prev_role = seen_hashes.get(h_val)
                if prev_role is not None and prev_role != role_name:
                    raise AssertionError(f"Duplicate image content crosses locked fold {f} roles: {prev_role} vs {role_name}")
                seen_hashes[h_val] = role_name

    test_counts = sum((pool[f"fold_{f}_role"].astype(str) == "test").astype(int) for f in range(outer_folds))
    if not np.all(test_counts == 1):
        raise AssertionError("Each track in locked manifest must belong to test in exactly one fold")

    # Rebuild rare_class_exceptions & exclusions consistently from locked pool.
    rare_rows = []
    for f in range(outer_folds):
        r_col = f"fold_{f}_role"
        non_test = pool[pool["outer_fold"] != f]
        for cls_id, grp in non_test.groupby("class_id", sort=True):
            roles_list = grp[r_col].astype(str).tolist()
            counts = {r: roles_list.count(r) for r in INNER_ROLES}
            missing_roles = [r for r, cnt in counts.items() if cnt == 0]
            if missing_roles:
                rare_rows.append({
                    "fold": int(f),
                    "class_id": int(cls_id),
                    "non_test_tracks": int(len(grp)),
                    "backbone_train": counts["backbone_train"],
                    "backbone_val": counts["backbone_val"],
                    "dev_fit": counts["dev_fit"],
                    "dev_cal": counts["dev_cal"],
                    "missing_roles": ",".join(missing_roles),
                })

    pool_set = set(pool["track_id"])
    excl_rows = [] if exclusions_df is None else exclusions_df.to_dict("records")
    seen_non_pilot_hashes: dict[str, str] = {}
    for r in pool.sort_values("track_id").itertuples(index=False):
        seen_non_pilot_hashes[r.frame0_pixel_sha] = r.track_id
        seen_non_pilot_hashes[r.frame15_pixel_sha] = r.track_id
    for r in pre_dedup_df.sort_values("track_id").itertuples(index=False):
        tid = str(r.track_id)
        if tid in pool_set:
            continue
        if tid in pilot_set:
            excl_rows.append({
                "track_id": tid,
                "class_id": int(r.class_id),
                "reason": "pilot_excluded",
                "category": "pilot_exclusion",
                "detail": str(pilot_info.get("source", "pilot")),
            })
        elif r.frame0_pixel_sha in pilot_pixel_hashes or r.frame15_pixel_sha in pilot_pixel_hashes:
            excl_rows.append({
                "track_id": tid,
                "class_id": int(r.class_id),
                "reason": "duplicate_of_pilot_image",
                "category": "duplicate_image_content",
                "detail": "pixel hash matches historical pilot track",
            })
        else:
            dup_of = seen_non_pilot_hashes.get(r.frame0_pixel_sha) or seen_non_pilot_hashes.get(r.frame15_pixel_sha)
            excl_rows.append({
                "track_id": tid,
                "class_id": int(r.class_id),
                "reason": "duplicate_image_content" if dup_of is not None else "excluded_from_locked_manifest",
                "category": "duplicate_image_content" if dup_of is not None else "locked_manifest_exclusion",
                "detail": f"duplicates={dup_of}" if dup_of is not None else str(lock_path),
            })

    updated_exclusions = pd.DataFrame(excl_rows, columns=["track_id", "class_id", "reason", "category", "detail"])
    rare_df = pd.DataFrame(
        rare_rows,
        columns=["fold", "class_id", "non_test_tracks", *INNER_ROLES, "missing_roles"],
    )
    fold_sizes = {int(f): int((pool["outer_fold"] == f).sum()) for f in range(outer_folds)}
    summary = {
        "n_pool": int(len(pool)),
        "n_pilot_excluded_present": int(len(pilot_rows)),
        "fold_test_sizes": fold_sizes,
        "rare_class_exceptions_count": int(len(rare_df)),
        "split_seed": int(split_seed),
        "tie_break_seed": int(tie_seed),
        "manifest_source": "locked_external_manifest",
        "locked_manifest_path": str(lock_path),
        "roi_crop_corr_pool": roi_crop_correlation(pool, "proposal_pool"),
        "roi_crop_corr_pilot": roi_crop_correlation(pilot_rows, "pilot_eval"),
    }
    return pool, updated_exclusions.reset_index(drop=True), rare_df, summary
