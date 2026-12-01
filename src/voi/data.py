"""Build split-safe track pairs from Kaggle Train.csv."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

PAIR = re.compile(r"(\d+)_(\d+)_(\d+)\.(png|ppm|jpg|jpeg)", re.I)
COLUMNS = ["class_id", "track_id", "frame0", "frame15", "split"]
CONDITIONS = {"clean_clean": ("clean", "clean"), "blur_clean": ("gaussian", "clean"),
              "clean_blur": ("clean", "gaussian"), "blur_blur": ("gaussian", "gaussian")}
OOD = {"motion_clean": ("motion", "clean")}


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
    source = pd.read_csv(root / "Train.csv", usecols=["ClassId", "Path"])
    tracks = {}
    for label, name in source[["ClassId", "Path"]].itertuples(index=False, name=None):
        path = Path(name)
        match = PAIR.fullmatch(path.name)
        if not match or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected GTSRB path {name}")
        cls, track, frame = map(int, match.groups()[:3])
        if cls != label or not 0 <= cls < 43 or int(path.parent.name) != cls:
            raise ValueError(f"Conflicting label for {name}")
        frames = tracks.setdefault((cls, track), {})
        if frame in frames:
            raise ValueError(f"Duplicate frame {name}")
        frames[frame] = name
    rows = []
    for (cls, track), frames in sorted(tracks.items()):
        if any(i not in frames or not (root / frames[i]).is_file() for i in (0, 15)):
            raise ValueError(f"Incomplete pair {(cls, track)}")
        rows.append([cls, f"{cls:05d}_{track:05d}", frames[0], frames[15]])
    table = pd.DataFrame(rows, columns=COLUMNS[:-1])
    if previous:
        old = pd.read_csv(previous, dtype={"track_id": str})[COLUMNS]
        # Preserve the original order, membership and split, including older subsets.
        checked = old.merge(table, on=COLUMNS[:-1], how="left", indicator=True, validate="1:1")
        if not checked["_merge"].eq("both").all() or old.track_id.duplicated().any():
            raise ValueError("Existing manifest conflicts with Train.csv")
        table = old
    else:
        table["split"] = "train"
        rng = np.random.default_rng(cfg["split_seed"])
        for cls, group in table.groupby("class_id"):
            ids = rng.permutation(group.index)
            dev, test = [max(1, round(len(ids) * cfg[k])) for k in ("dev_fraction", "eval_fraction")]
            if dev + test >= len(ids):
                raise ValueError(f"Too few tracks in class {cls} for requested split")
            table.loc[ids[:dev], "split"] = "dev"
            table.loc[ids[dev:dev + test], "split"] = "eval"
    if set(table.split) != {"train", "dev", "eval"} or table.track_id.duplicated().any():
        raise ValueError("Expected disjoint train/dev/eval tracks")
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


def quality(im):
    """Paid only after acquire: luma contrast, horizontal/vertical edge energy."""
    y = np.asarray(im.convert("L"), dtype=np.float32) / 255
    return np.array([y.std(), np.abs(np.diff(y, axis=0)).mean(),
                     np.abs(np.diff(y, axis=1)).mean()])
