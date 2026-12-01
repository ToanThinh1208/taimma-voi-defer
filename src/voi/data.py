"""Build split-safe track pairs from Kaggle Train.csv."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

PAIR = re.compile(r"(\d+)_(\d+)_(\d+)\.(png|ppm|jpg|jpeg)", re.I)
COLUMNS = ["class_id", "track_id", "frame0", "frame15", "log_roi_area", "split"]
CONDITIONS = {"clean_clean": ("clean", "clean"), "blur_clean": ("gaussian", "clean"),
              "clean_blur": ("clean", "gaussian"), "blur_blur": ("gaussian", "gaussian")}
OOD = {"motion_clean": ("motion", "clean"), "clean_motion": ("clean", "motion")}
ROI_COLS = ["Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]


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
        old = pd.read_csv(previous, dtype={"track_id": str})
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


def read_image(path, corruption, cfg):
    with Image.open(path) as src:
        im = src.convert("RGB").resize((cfg["image_size"],) * 2, Image.Resampling.BILINEAR)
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
