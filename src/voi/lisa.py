"""LISA Traffic Sign and LISA Traffic Light full-frame track inventory, parsing, and synthetic smoke datasets."""
from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .data import dataset_root as gtsrb_dataset_root, digest, file_hash, pixel_content_hash

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".ppm"}
LISA_SIGN_ROI_SOURCE = "lisa_sign_fullframe_bbox"
LISA_LIGHT_ROI_SOURCE = "lisa_light_fullframe_bbox"

_COL_ALIASES = {
    "filename": "filename",
    "annotation tag": "annotation_tag",
    "sign type": "annotation_tag",
    "upper left corner x": "x1",
    "upper left x": "x1",
    "lower right corner x": "x2",
    "lower right x": "x2",
    "upper left corner y": "y1",
    "upper left y": "y1",
    "lower right corner y": "y2",
    "lower right y": "y2",
    "origin file": "origin_file",
    "origin frame number": "origin_frame_number",
    "origin track": "origin_track",
    "origin track frame number": "origin_track_frame_number",
    "occluded": "occluded",
    "on another road": "on_another_road",
    "occluded,on another road": "occluded_on_another_road",
}


def _find_lisa_sign_csvs(path: Path) -> list[Path]:
    path = Path(path)
    if not path.exists():
        return []
    csv_files = sorted(p for p in path.rglob("*.csv") if p.is_file())
    all_ann = [p for p in csv_files if p.name.lower() == "allannotations.csv"]
    if all_ann:
        return all_ann
    cands = [
        p for p in csv_files
        if p.name.lower().startswith("frameannotations")
        and "box" not in p.name.lower()
        and "bulb" not in p.name.lower()
    ]
    return cands


def _find_lisa_light_csvs(path: Path, annotation_mode: str = "box") -> list[Path]:
    path = Path(path)
    if not path.exists():
        return []
    mode = str(annotation_mode).lower()
    target = "frameannotationsbulb.csv" if mode == "bulb" else "frameannotationsbox.csv"
    csv_files = sorted(p for p in path.rglob("*.csv") if p.is_file())
    matches = [p for p in csv_files if p.name.lower() == target]
    if not matches and mode == "box":
        matches = [p for p in csv_files if p.name.lower() == "frameannotations.csv"]
    if matches:
        path_res = path.resolve()
        non_sample = []
        for p in matches:
            try:
                rel_parts = p.resolve().relative_to(path_res).parts
            except ValueError:
                rel_parts = p.parts
            if not any(part.lower().startswith("sample-") for part in rel_parts):
                non_sample.append(p)
        if non_sample:
            matches = non_sample
    return matches


def _dir_has_images(path: Path) -> bool:
    return any(f.is_file() and f.suffix.lower() in IMAGE_EXTS for f in path.rglob("*"))


def lisa_sign_root(path) -> Path:
    """Locate the dataset root directory for LISA Traffic Sign."""
    p = Path(path)
    if (p / "allAnnotations.csv").is_file():
        return p
    csvs = _find_lisa_sign_csvs(p)
    if not csvs:
        raise ValueError(f"Could not find LISA Traffic Sign annotations (allAnnotations.csv) under {p}")
    p_res = p.resolve()
    parents = [c.resolve().parent for c in csvs]
    common = parents[0] if len(parents) == 1 else Path(os.path.commonpath([str(pt) for pt in parents]))
    cur = common
    while not _dir_has_images(cur):
        if cur == p_res or p_res not in cur.parents:
            return p_res
        cur = cur.parent
    return cur


def lisa_light_root(path, annotation_mode: str = "box") -> Path:
    """Locate the dataset root directory for LISA Traffic Light."""
    p = Path(path)
    csvs = _find_lisa_light_csvs(p, annotation_mode=annotation_mode)
    if not csvs:
        raise ValueError(f"Could not find LISA Traffic Light annotations (frameAnnotationsBOX.csv) under {p}")
    # If passing /kaggle/input or nested wrapper dirs, descend to the specific dataset directory containing the CSVs.
    resolved_csvs = [c.resolve() for c in csvs]
    cur = p.resolve()
    stop_names = {
        "dayTrain",
        "nightTrain",
        "Annotations",
        "daySequence1",
        "daySequence2",
        "nightSequence1",
        "nightSequence2",
        "sample-dayClip6",
        "sample-nightClip1",
    }
    while cur.is_dir():
        next_dir = None
        for child in sorted(cur.iterdir()):
            if (
                child.is_dir()
                and child.name not in stop_names
                and all(child.resolve() in c.parents for c in resolved_csvs)
                and _dir_has_images(child)
            ):
                next_dir = child.resolve()
                break
        if next_dir is None:
            break
        cur = next_dir
    return cur


def resolve_dataset_root(path, dataset: str = "gtsrb", cfg: dict | None = None) -> Path:
    """Resolve dataset root directory for gtsrb, lisa_sign, or lisa_light."""
    ds = str(dataset or "gtsrb").lower()
    if ds == "gtsrb":
        return gtsrb_dataset_root(path)
    if ds == "lisa_sign":
        return lisa_sign_root(path)
    if ds == "lisa_light":
        l_cfg = (cfg or {}).get("lisa", {})
        return lisa_light_root(path, annotation_mode=str(l_cfg.get("annotation_mode", "box")))
    raise ValueError(f"Unknown dataset: {dataset!r}")


def _discover_unique_csvs(csv_paths: list[Path], root: Path) -> list[tuple[Path, str]]:
    """Deduplicate identical annotation CSV copies (e.g. Kaggle nested Annotations/Annotations)."""
    seen_sha: set[str] = set()
    unique: list[tuple[Path, str]] = []
    # Prefer shorter relative paths first when identical CSVs exist in nested folders.
    ordered = sorted(csv_paths, key=lambda p: (len(p.parts), p.as_posix()))
    for p in ordered:
        sha = file_hash(p)
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = p.as_posix()
        unique.append((p, rel))
    return unique


def dataset_data_sha(root: Path, dataset: str = "gtsrb", cfg: dict | None = None) -> str:
    """Compute a deterministic hash covering all source annotation CSVs for the dataset."""
    root = Path(root)
    ds = str(dataset or "gtsrb").lower()
    if ds == "gtsrb":
        return file_hash(root / "Train.csv")
    if ds == "lisa_sign":
        csvs = _find_lisa_sign_csvs(root)
        if not csvs:
            raise ValueError(f"No LISA Traffic Sign CSVs found under {root}")
        items = [(rel, file_hash(p)) for p, rel in _discover_unique_csvs(csvs, root)]
        return digest(sorted(items))
    if ds == "lisa_light":
        l_cfg = (cfg or {}).get("lisa", {})
        csvs = _find_lisa_light_csvs(root, annotation_mode=str(l_cfg.get("annotation_mode", "box")))
        if not csvs:
            raise ValueError(f"No LISA Traffic Light CSVs found under {root}")
        items = [(rel, file_hash(p)) for p, rel in _discover_unique_csvs(csvs, root)]
        return digest(sorted(items))
    raise ValueError(f"Unknown dataset: {dataset!r}")


def _read_lisa_csv(csv_path: Path) -> pd.DataFrame:
    """Read a LISA semicolon- or comma-delimited annotation CSV with normalized columns."""
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)
    first_line = sample.splitlines()[0] if sample.splitlines() else ""
    sep = ";" if first_line.count(";") >= first_line.count(",") else ","
    df = pd.read_csv(csv_path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rename_map = {}
    for col in df.columns:
        norm = re.sub(r"[\s_]+", " ", str(col).strip()).lower()
        rename_map[col] = _COL_ALIASES.get(norm, norm)
    df = df.rename(columns=rename_map)

    if "occluded_on_another_road" in df.columns:
        occ_vals = []
        road_vals = []
        for raw in df["occluded_on_another_road"].astype(str):
            parts = [p.strip() for p in raw.split(",")]
            occ_vals.append(parts[0] if len(parts) >= 1 and parts[0] != "" else "0")
            road_vals.append(parts[1] if len(parts) >= 2 and parts[1] != "" else "0")
        if "occluded" not in df.columns:
            df["occluded"] = occ_vals
        if "on_another_road" not in df.columns:
            df["on_another_road"] = road_vals

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    return df


def _index_images(root: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """Index all image files under root by normalized relative path and lowercase basename."""
    root_res = root.resolve()
    by_rel: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}
    for p in sorted(root_res.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(root_res).as_posix()
        by_rel[rel] = p
        by_name.setdefault(p.name.lower(), []).append(p)
    return by_rel, by_name


def _cached_file_hash(p: Path, hash_cache: dict[Path, str] | None) -> str:
    if hash_cache is None:
        return file_hash(p)
    res = hash_cache.get(p)
    if res is None:
        res = file_hash(p)
        hash_cache[p] = res
    return res


def _is_in_sample_dir(path: Path, root_res: Path) -> bool:
    try:
        rel_parts = path.resolve().relative_to(root_res).parts
    except ValueError:
        rel_parts = path.parts
    return any(part.lower().startswith("sample-") for part in rel_parts)


def _resolve_lisa_image_path(
    root: Path,
    csv_dir: Path,
    raw_filename: str,
    by_rel: dict[str, Path],
    by_name: dict[str, list[Path]],
    clip_hint: str | None = None,
    hash_cache: dict[Path, str] | None = None,
) -> tuple[str | None, str | None]:
    """Resolve an image path from LISA Filename column; return (rel_posix, failure_reason)."""
    root_res = root.resolve()
    norm_fn = str(raw_filename).replace("\\", "/").lstrip("./")
    if not norm_fn:
        return None, "missing_filename"

    # 1. Direct relative path under root or csv_dir.
    for base in (root_res, csv_dir.resolve()):
        cand = (base / norm_fn).resolve()
        if cand.is_file() and root_res in cand.parents:
            return cand.relative_to(root_res).as_posix(), None

    if norm_fn in by_rel:
        return norm_fn, None

    bname = Path(norm_fn).name.lower()
    cands = by_name.get(bname, [])
    if not cands:
        return None, "missing_image_file"

    csv_is_sample = _is_in_sample_dir(csv_dir, root_res)

    # 1b. Case-insensitive relative / suffix match among basename candidates.
    norm_low = norm_fn.lower()
    suffix = "/" + norm_low
    suffix_cands = []
    for p_cand in cands:
        rel_low = p_cand.relative_to(root_res).as_posix().lower()
        if rel_low == norm_low or rel_low.endswith(suffix):
            suffix_cands.append(p_cand)
    if not csv_is_sample:
        non_sample_suffix = [c for c in suffix_cands if not _is_in_sample_dir(c, root_res)]
        if non_sample_suffix:
            suffix_cands = non_sample_suffix
    if len(suffix_cands) == 1:
        return suffix_cands[0].relative_to(root_res).as_posix(), None
    if len(suffix_cands) > 1:
        hashes = {_cached_file_hash(c, hash_cache) for c in suffix_cands}
        if len(hashes) == 1:
            chosen = sorted(suffix_cands, key=lambda c: (len(c.parts), c.as_posix()))[0]
            return chosen.relative_to(root_res).as_posix(), None

    # 2. Basename lookup (handles Kaggle dayTraining/ -> dayTrain/dayClipX/frames/ quirks).
    filtered = list(cands)
    if not csv_is_sample:
        non_sample = [c for c in filtered if not _is_in_sample_dir(c, root_res)]
        if non_sample:
            filtered = non_sample
    if clip_hint:
        hint_low = clip_hint.lower()
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(hint_low)}(?![a-z0-9])")
        hinted = [c for c in filtered if pat.search(c.parent.as_posix().lower())]
        if hinted:
            filtered = hinted
    frames_cands = [c for c in filtered if "frames" in [pt.lower() for pt in c.parts]]
    if frames_cands:
        filtered = frames_cands

    if len(filtered) == 1:
        return filtered[0].relative_to(root_res).as_posix(), None

    # Multiple candidates (e.g. doubly extracted Kaggle archive): safe iff identical file bytes.
    hashes = {_cached_file_hash(c, hash_cache) for c in filtered}
    if len(hashes) == 1:
        chosen = sorted(filtered, key=lambda c: (len(c.parts), c.as_posix()))[0]
        return chosen.relative_to(root_res).as_posix(), None
    return None, "ambiguous_image_path"


def _parse_int_opt(val) -> int | None:
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    if not np.isfinite(f):
        return None
    return int(round(f))


def _parse_float_opt(val) -> float | None:
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if np.isfinite(f) else None


def _select_temporal_pair(
    frames: dict[int, dict],
    min_gap: int,
    target_gap: int,
) -> tuple[dict, dict, int] | None:
    """Select (frame0_entry, frame15_entry, gap) from sorted track frames."""
    if len(frames) < 2:
        return None
    ordered_nums = sorted(frames.keys())
    t0 = ordered_nums[0]
    f0 = frames[t0]
    cands = [t for t in ordered_nums[1:] if (t - t0) >= int(min_gap)]
    if not cands:
        return None
    t15 = min(cands, key=lambda t: (abs((t - t0) - int(target_gap)), t))
    return f0, frames[t15], int(t15 - t0)


def _clamp_bbox_to_image(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    min_side_px: float,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = bbox
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        return None
    cx1 = max(0.0, min(float(width), float(x1)))
    cy1 = max(0.0, min(float(height), float(y1)))
    cx2 = max(0.0, min(float(width), float(x2)))
    cy2 = max(0.0, min(float(height), float(y2)))
    if (cx2 - cx1) < float(min_side_px) or (cy2 - cy1) < float(min_side_px):
        return None
    return (cx1, cy1, cx2, cy2)


def _infer_clip_hint(raw_filename: str, origin_file: str, csv_rel: str) -> str | None:
    for text in (raw_filename, origin_file, csv_rel):
        m = re.search(r"((?:day|night)(?:Clip|Sequence)\d+)", str(text), re.I)
        if m:
            return m.group(1)
    return None


def _infer_lighting_and_split(csv_rel: str, origin_file: str, raw_filename: str) -> tuple[str, str]:
    joined = f"{csv_rel}|{origin_file}|{raw_filename}".lower()
    lighting = "night" if "night" in joined else "day"
    source_split = "test_sequence" if "sequence" in joined else "train_clip"
    return lighting, source_split


def _extract_clip_name(csv_rel: str, origin_file: str, raw_filename: str) -> str:
    hint = _infer_clip_hint(raw_filename, origin_file, csv_rel)
    if hint:
        return hint
    if origin_file:
        return Path(origin_file).stem
    return Path(csv_rel).parent.name or "clip_0"


def _parse_filename_frame_num(raw_filename: str) -> int | None:
    """Extract trailing frame index from LISA filenames like dayClip1--00042.jpg."""
    name = Path(str(raw_filename).replace("\\", "/")).name
    m = re.search(r"--(\d+)\.[^.]+$", name)
    if not m:
        m = re.search(r"(\d+)\.[^.]+$", name)
    if not m:
        return None
    return _parse_int_opt(m.group(1))


def _is_clip_level_origin_track(origin_track: str, clip_name: str, origin_file: str) -> bool:
    """Return True when Origin track identifies the whole clip rather than a single object."""
    ot = str(origin_track or "").strip()
    if not ot:
        return True
    ot_norm = ot.replace("\\", "/").strip().lower()
    clip_low = str(clip_name or "").strip().lower()
    if clip_low and (ot_norm == clip_low or Path(ot_norm).stem == clip_low):
        return True
    of_norm = str(origin_file or "").strip().replace("\\", "/").lower()
    if of_norm and ot_norm == of_norm:
        return True
    return False


def _bbox_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    denom = a1 + a2 - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def _solve_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Solve 1-to-1 min-cost matching over finite/eligible entries (< 1e5)."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        r_ind, c_ind = linear_sum_assignment(cost_matrix)
        return [
            (int(r), int(c))
            for r, c in zip(r_ind.tolist(), c_ind.tolist())
            if float(cost_matrix[r, c]) < 1e5
        ]
    except Exception:
        candidates = []
        for r in range(n_rows):
            for c in range(n_cols):
                val = float(cost_matrix[r, c])
                if val < 1e5:
                    candidates.append((val, r, c))
        candidates.sort()
        used_r: set[int] = set()
        used_c: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, r, c in candidates:
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                matches.append((r, c))
        return matches


def _associate_clip_detections_geometric(detections: list[dict], l_cfg: dict) -> list[dict]:
    """Associate per-frame bounding boxes into physical object tracks purely geometrically (no label leakage)."""
    if not detections:
        return []

    max_frame_gap = int(l_cfg.get("track_max_frame_gap", 3))
    min_iou = float(l_cfg.get("track_min_iou", 0.15))
    max_norm_dist = float(l_cfg.get("track_max_norm_dist", 1.25))
    max_px_per_frame = float(l_cfg.get("track_max_px_per_frame", 45.0))

    by_frame: dict[int, list[dict]] = {}
    for det in detections:
        by_frame.setdefault(int(det["frame_num"]), []).append(det)

    # Deduplicate exact-same boxes within each frame without dropping conflicting tags.
    dedup_by_frame: dict[int, list[dict]] = {}
    for f_num, dets in sorted(by_frame.items()):
        seen_boxes: dict[tuple[float, float, float, float], dict] = {}
        ordered_dets = sorted(
            dets,
            key=lambda d: (
                float(d["bbox"][0]),
                float(d["bbox"][1]),
                float(d["bbox"][2]),
                float(d["bbox"][3]),
                str(d["raw_fn"]),
                str(d["tag"]),
            ),
        )
        for d in ordered_dets:
            b = d["bbox"]
            b_key = (round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1))
            if b_key in seen_boxes:
                seen_boxes[b_key]["tags"].add(str(d["tag"]))
            else:
                entry = dict(d)
                entry["tags"] = {str(d["tag"])}
                seen_boxes[b_key] = entry
        dedup_by_frame[f_num] = list(seen_boxes.values())

    active_tracks: list[dict] = []
    finished_tracks: list[dict] = []

    for f_num in sorted(dedup_by_frame.keys()):
        still_active: list[dict] = []
        for trk in active_tracks:
            if (f_num - int(trk["last_frame"])) > max_frame_gap:
                finished_tracks.append(trk)
            else:
                still_active.append(trk)
        active_tracks = still_active

        cur_dets = dedup_by_frame[f_num]
        if active_tracks and cur_dets:
            cost_mat = np.full((len(active_tracks), len(cur_dets)), 1e6, dtype=np.float64)
            for ti, trk in enumerate(active_tracks):
                dt = int(f_num - int(trk["last_frame"]))
                if dt < 1 or dt > max_frame_gap:
                    continue
                b1 = trk["last_obs"]["bbox"]
                w1 = max(1.0, b1[2] - b1[0])
                h1 = max(1.0, b1[3] - b1[1])
                cx1 = 0.5 * (b1[0] + b1[2])
                cy1 = 0.5 * (b1[1] + b1[3])
                area1 = w1 * h1

                if trk["prev_obs"] is not None:
                    pb = trk["prev_obs"]["bbox"]
                    pdt = max(1, int(trk["last_obs"]["frame_num"]) - int(trk["prev_obs"]["frame_num"]))
                    pcx = 0.5 * (pb[0] + pb[2])
                    pcy = 0.5 * (pb[1] + pb[3])
                    vx = max(-40.0, min(40.0, (cx1 - pcx) / float(pdt)))
                    vy = max(-40.0, min(40.0, (cy1 - pcy) / float(pdt)))
                else:
                    vx, vy = 0.0, 0.0

                pred_cx = cx1 + vx * float(dt)
                pred_cy = cy1 + vy * float(dt)
                shifted_b1 = (b1[0] + vx * dt, b1[1] + vy * dt, b1[2] + vx * dt, b1[3] + vy * dt)

                for di, det in enumerate(cur_dets):
                    b2 = det["bbox"]
                    w2 = max(1.0, b2[2] - b2[0])
                    h2 = max(1.0, b2[3] - b2[1])
                    cx2 = 0.5 * (b2[0] + b2[2])
                    cy2 = 0.5 * (b2[1] + b2[3])
                    area2 = w2 * h2

                    area_ratio = max(area1, area2) / max(1.0, min(area1, area2))
                    if area_ratio > (2.5 + 0.5 * float(dt)):
                        continue

                    iou = max(_bbox_iou(b1, b2), _bbox_iou(shifted_b1, b2))
                    dist = math.hypot(cx2 - pred_cx, cy2 - pred_cy)
                    scale = max(math.hypot(w1, h1), math.hypot(w2, h2), 16.0)
                    norm_dist = dist / (scale * (1.0 + 0.35 * float(dt - 1)))

                    eligible = (iou >= min_iou) or (
                        norm_dist <= max_norm_dist and dist <= (max_px_per_frame * float(dt))
                    )
                    if eligible:
                        cost_mat[ti, di] = (
                            (1.0 - iou)
                            + 0.5 * norm_dist
                            + 0.1 * abs(math.log(max(area2, 1.0) / max(area1, 1.0)))
                        )

            matches = _solve_assignment(cost_mat)
        else:
            matches = []

        matched_trks = {ti for ti, _ in matches}
        matched_dets = {di for _, di in matches}

        for ti, di in matches:
            trk = active_tracks[ti]
            det = cur_dets[di]
            trk["prev_obs"] = trk["last_obs"]
            trk["last_obs"] = det
            trk["last_frame"] = int(f_num)
            trk["frames"][int(f_num)] = det
            trk["tags"].update(det["tags"])

        for di, det in enumerate(cur_dets):
            if di in matched_dets:
                continue
            active_tracks.append({
                "origin_file": det["clip_name"],
                "lighting_condition": det["lighting_condition"],
                "source_split": det["source_split"],
                "frames": {int(f_num): det},
                "tags": set(det["tags"]),
                "prev_obs": None,
                "last_obs": det,
                "last_frame": int(f_num),
                "dup_frame": False,
            })

    all_tracks = finished_tracks + active_tracks
    all_tracks.sort(
        key=lambda t: (
            min(t["frames"].keys()),
            t["frames"][min(t["frames"].keys())]["bbox"][0],
            t["frames"][min(t["frames"].keys())]["bbox"][1],
        )
    )
    clip_name = all_tracks[0]["origin_file"]
    for idx_k, trk in enumerate(all_tracks):
        trk["origin_track"] = f"{clip_name}__geo_{idx_k:05d}"
    return all_tracks


def _select_bucket_frame_source(rows: list[dict]) -> str:
    """Choose the best non-degenerate frame-number field for a LISA Light bucket."""
    candidates = (
        ("t_track", "origin_track_frame_number"),
        ("t_orig", "origin_frame_number_fallback"),
        ("t_file", "filename_frame_number_fallback"),
    )
    best_key = "t_track"
    best_score = (-1, -1)
    for field_key, _ in candidates:
        fn_by_num: dict[int, set[str]] = {}
        valid_count = 0
        for r in rows:
            val = r.get(field_key)
            if val is None:
                continue
            valid_count += 1
            fn_by_num.setdefault(int(val), set()).add(str(r["raw_fn"]))
        if valid_count == 0:
            continue
        non_degenerate = all(len(fns) == 1 for fns in fn_by_num.values())
        score = (1 if non_degenerate else 0, valid_count)
        if score > best_score:
            best_score = score
            best_key = field_key
    return best_key


def _scan_lisa_common(
    root: Path,
    csv_records: list[tuple[Path, str]],
    cfg: dict | None,
    dataset_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    l_cfg = (cfg or {}).get("lisa", {})
    min_gap = int(l_cfg.get("min_frame_gap", 3 if dataset_name == "lisa_sign" else 5))
    target_gap = int(l_cfg.get("target_frame_gap", 10 if dataset_name == "lisa_sign" else 15))
    min_tracks_per_class = int(l_cfg.get("min_tracks_per_class", 6))
    min_roi_side_px = float(l_cfg.get("min_roi_side_px", 4))
    exclude_on_another_road = bool(l_cfg.get("exclude_on_another_road", True))
    exclude_occluded = bool(l_cfg.get("exclude_occluded", False))
    exclude_state_transitions = bool(l_cfg.get("exclude_state_transition_tracks", True))
    track_assoc_cfg = str(l_cfg.get("track_association", "auto")).lower()
    label_map = l_cfg.get("label_map") or {}

    root = Path(root).resolve()
    by_rel, by_name = _index_images(root)
    hash_cache: dict[Path, str] = {}
    img_size_cache: dict[str, tuple[int, int]] = {}

    exclusions: list[dict] = []
    tracks: dict[tuple[str, str], dict] = {}
    light_buckets: dict[tuple[str, str], list[dict]] = {}
    total_csv_rows = 0
    frame_num_source_counts = {
        "origin_track_frame_number": 0,
        "origin_frame_number_fallback": 0,
        "filename_frame_number_fallback": 0,
    }
    raw_tag_counts: dict[str, int] = {}
    assoc_summary = {"origin_track_buckets": 0, "geometric_iou_buckets": 0, "origin_track_tracks": 0, "geometric_iou_tracks": 0}

    for csv_path, csv_rel in csv_records:
        df = _read_lisa_csv(csv_path)
        total_csv_rows += int(len(df))
        if dataset_name == "lisa_light":
            req_cols = ["filename", "annotation_tag", "x1", "y1", "x2", "y2"]
        else:
            req_cols = ["filename", "annotation_tag", "x1", "y1", "x2", "y2", "origin_track"]
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise ValueError(f"LISA CSV {csv_path} missing required columns {missing}; found {list(df.columns)}")

        has_track_fnum = "origin_track_frame_number" in df.columns
        has_orig_fnum = "origin_frame_number" in df.columns
        if dataset_name != "lisa_light" and not has_track_fnum and not has_orig_fnum:
            raise ValueError(f"LISA CSV {csv_path} missing both 'Origin track frame number' and 'Origin frame number'")

        for row_idx, row in enumerate(df.to_dict("records")):
            raw_fn = str(row.get("filename", "")).strip()
            raw_tag = str(row.get("annotation_tag", "")).strip()
            tag = str(label_map.get(raw_tag, raw_tag)).strip()
            origin_file = str(row.get("origin_file", "")).strip()
            origin_track = str(row.get("origin_track", "")).strip()

            if not tag:
                exclusions.append({
                    "track_id": f"{csv_rel}:row_{row_idx}",
                    "class_id": -1,
                    "reason": "missing_annotation_tag",
                    "category": "identity_conflict",
                    "detail": raw_fn,
                })
                continue
            raw_tag_counts[tag] = raw_tag_counts.get(tag, 0) + 1

            if dataset_name != "lisa_light" and not origin_track:
                exclusions.append({
                    "track_id": f"{csv_rel}:row_{row_idx}",
                    "class_id": -1,
                    "reason": "missing_origin_track",
                    "category": "identity_conflict",
                    "detail": f"tag={tag}, file={raw_fn}",
                })
                continue

            if dataset_name == "lisa_sign":
                if exclude_on_another_road and _parse_int_opt(row.get("on_another_road", "0")) == 1:
                    exclusions.append({
                        "track_id": f"{origin_file}|{origin_track}",
                        "class_id": -1,
                        "reason": "on_another_road",
                        "category": "lisa_filter",
                        "detail": f"tag={tag}, file={raw_fn}",
                    })
                    continue
                if exclude_occluded and _parse_int_opt(row.get("occluded", "0")) == 1:
                    exclusions.append({
                        "track_id": f"{origin_file}|{origin_track}",
                        "class_id": -1,
                        "reason": "occluded",
                        "category": "lisa_filter",
                        "detail": f"tag={tag}, file={raw_fn}",
                    })
                    continue

            t_track = _parse_int_opt(row.get("origin_track_frame_number", "")) if has_track_fnum else None
            t_orig = _parse_int_opt(row.get("origin_frame_number", "")) if has_orig_fnum else None
            t_file = _parse_filename_frame_num(raw_fn) if dataset_name == "lisa_light" else None

            if dataset_name != "lisa_light":
                if t_track is not None:
                    t_num = t_track
                    frame_num_source_counts["origin_track_frame_number"] += 1
                else:
                    t_num = t_orig
                    if t_num is None:
                        exclusions.append({
                            "track_id": f"{origin_file or csv_rel}|{origin_track}",
                            "class_id": -1,
                            "reason": "missing_frame_number",
                            "category": "identity_conflict",
                            "detail": f"tag={tag}, file={raw_fn}",
                        })
                        continue
                    frame_num_source_counts["origin_frame_number_fallback"] += 1
            else:
                t_num = t_track if t_track is not None else (t_orig if t_orig is not None else t_file)

            x1 = _parse_float_opt(row.get("x1"))
            y1 = _parse_float_opt(row.get("y1"))
            x2 = _parse_float_opt(row.get("x2"))
            y2 = _parse_float_opt(row.get("y2"))
            if None in (x1, y1, x2, y2) or x2 <= x1 or y2 <= y1 or (x2 - x1) < min_roi_side_px or (y2 - y1) < min_roi_side_px:
                exclusions.append({
                    "track_id": f"{origin_file or csv_rel}|{origin_track or raw_fn}",
                    "class_id": -1,
                    "reason": "invalid_roi",
                    "category": "invalid_roi",
                    "detail": f"frame={t_num}, box=({x1},{y1},{x2},{y2})",
                })
                continue

            if dataset_name == "lisa_light":
                clip_name = _extract_clip_name(csv_rel, origin_file, raw_fn)
                lighting, src_split = _infer_lighting_and_split(csv_rel, origin_file, raw_fn)
                eff_origin_track = origin_track or clip_name
                is_clip_lvl = _is_clip_level_origin_track(eff_origin_track, clip_name, origin_file)
                bucket_key = "__clip__" if is_clip_lvl else eff_origin_track
                light_buckets.setdefault((clip_name, bucket_key), []).append({
                    "raw_fn": raw_fn,
                    "csv_dir": csv_path.parent,
                    "csv_rel": csv_rel,
                    "clip_hint": _infer_clip_hint(raw_fn, origin_file, csv_rel),
                    "clip_name": clip_name,
                    "origin_track": eff_origin_track,
                    "lighting_condition": lighting,
                    "source_split": src_split,
                    "tag": tag,
                    "bbox": (x1, y1, x2, y2),
                    "t_track": t_track,
                    "t_orig": t_orig,
                    "t_file": t_file,
                })
                continue

            group_origin = origin_file or csv_rel
            trk_key = (group_origin, origin_track)
            trk_entry = tracks.setdefault(
                trk_key,
                {
                    "origin_file": group_origin,
                    "origin_track": origin_track,
                    "lighting_condition": "day",
                    "source_split": "all",
                    "frames": {},
                    "tags": set(),
                    "dup_frame": False,
                },
            )
            trk_entry["tags"].add(tag)
            if t_num in trk_entry["frames"]:
                prev = trk_entry["frames"][t_num]
                if prev["raw_fn"] != raw_fn or prev["bbox"] != (x1, y1, x2, y2):
                    trk_entry["dup_frame"] = True
                continue
            trk_entry["frames"][t_num] = {
                "raw_fn": raw_fn,
                "csv_dir": csv_path.parent,
                "clip_hint": _infer_clip_hint(raw_fn, origin_file, csv_rel),
                "tag": tag,
                "bbox": (x1, y1, x2, y2),
                "frame_num": int(t_num),
            }

    if dataset_name == "lisa_light":
        src_count_names = {
            "t_track": "origin_track_frame_number",
            "t_orig": "origin_frame_number_fallback",
            "t_file": "filename_frame_number_fallback",
        }
        for (clip_name, bucket_key), b_rows in sorted(light_buckets.items()):
            f_field = _select_bucket_frame_source(b_rows)
            valid_dets: list[dict] = []
            bboxes_by_frame: dict[int, set[tuple[float, float, float, float]]] = {}
            for r in b_rows:
                f_val = r.get(f_field)
                if f_val is None:
                    # Try remaining frame-number fields before excluding.
                    alt_field = next((fk for fk in ("t_track", "t_orig", "t_file") if r.get(fk) is not None), None)
                    if alt_field is None:
                        exclusions.append({
                            "track_id": f"{clip_name}|{r['origin_track']}",
                            "class_id": -1,
                            "reason": "missing_frame_number",
                            "category": "identity_conflict",
                            "detail": f"tag={r['tag']}, file={r['raw_fn']}",
                        })
                        continue
                    f_val = r[alt_field]
                    frame_num_source_counts[src_count_names[alt_field]] += 1
                else:
                    frame_num_source_counts[src_count_names[f_field]] += 1
                det = dict(r)
                det["frame_num"] = int(f_val)
                valid_dets.append(det)
                b = det["bbox"]
                bboxes_by_frame.setdefault(int(f_val), set()).add(
                    (round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1))
                )

            if not valid_dets:
                continue

            has_multi_box_frame = any(len(bset) > 1 for bset in bboxes_by_frame.values())
            use_geo = (track_assoc_cfg == "iou") or (
                track_assoc_cfg == "auto" and (bucket_key == "__clip__" or has_multi_box_frame)
            )
            if use_geo:
                assoc_summary["geometric_iou_buckets"] += 1
                geo_tracks = _associate_clip_detections_geometric(valid_dets, l_cfg)
                assoc_summary["geometric_iou_tracks"] += int(len(geo_tracks))
                for g_trk in geo_tracks:
                    tracks[(clip_name, g_trk["origin_track"])] = g_trk
            else:
                assoc_summary["origin_track_buckets"] += 1
                trk_entry = {
                    "origin_file": clip_name,
                    "origin_track": bucket_key,
                    "lighting_condition": valid_dets[0]["lighting_condition"],
                    "source_split": valid_dets[0]["source_split"],
                    "frames": {},
                    "tags": set(),
                    "dup_frame": False,
                }
                for det in valid_dets:
                    f_num = int(det["frame_num"])
                    trk_entry["tags"].add(det["tag"])
                    if f_num in trk_entry["frames"]:
                        prev = trk_entry["frames"][f_num]
                        if prev["raw_fn"] != det["raw_fn"] or prev["bbox"] != det["bbox"]:
                            trk_entry["dup_frame"] = True
                        continue
                    trk_entry["frames"][f_num] = det
                tracks[(clip_name, bucket_key)] = trk_entry
                assoc_summary["origin_track_tracks"] += 1

    candidate_rows = []
    for idx_t, ((grp_origin, orig_track), entry) in enumerate(sorted(tracks.items())):
        tid = f"{dataset_name}_{idx_t:06d}"
        tags = sorted(entry["tags"])
        if entry["dup_frame"]:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "duplicate_frame_in_csv",
                "category": "identity_conflict",
                "detail": f"{grp_origin}|{orig_track}",
            })
            continue

        if len(tags) > 1 and (dataset_name == "lisa_sign" or exclude_state_transitions):
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "state_transition_in_track" if dataset_name == "lisa_light" else "label_conflict_in_track",
                "category": "state_transition" if dataset_name == "lisa_light" else "identity_conflict",
                "detail": f"tags={tags}",
            })
            continue

        pair = _select_temporal_pair(entry["frames"], min_gap=min_gap, target_gap=target_gap)
        if pair is None:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "short_track_insufficient_gap",
                "category": "missing_pair",
                "detail": f"n_frames={len(entry['frames'])}, frames={sorted(entry['frames'].keys())}",
            })
            continue
        f0, f15, gap = pair
        if f0["tag"] != f15["tag"]:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "state_transition_in_track",
                "category": "state_transition",
                "detail": f"f0={f0['tag']} -> f15={f15['tag']}",
            })
            continue

        rel0, err0 = _resolve_lisa_image_path(
            root, f0["csv_dir"], f0["raw_fn"], by_rel, by_name, f0["clip_hint"], hash_cache=hash_cache
        )
        rel15, err15 = _resolve_lisa_image_path(
            root, f15["csv_dir"], f15["raw_fn"], by_rel, by_name, f15["clip_hint"], hash_cache=hash_cache
        )
        if rel0 is None or rel15 is None:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": err0 or err15 or "missing_image_file",
                "category": "missing_pair",
                "detail": f"{f0['raw_fn']} | {f15['raw_fn']}",
            })
            continue

        p0 = root / rel0
        p15 = root / rel15
        try:
            if rel0 in img_size_cache:
                w0, h0 = img_size_cache[rel0]
            else:
                with Image.open(p0) as im0:
                    w0, h0 = im0.size
                img_size_cache[rel0] = (int(w0), int(h0))
            if rel15 in img_size_cache:
                w15, h15 = img_size_cache[rel15]
            else:
                with Image.open(p15) as im15:
                    w15, h15 = im15.size
                img_size_cache[rel15] = (int(w15), int(h15))
        except Exception as exc:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "unreadable_image",
                "category": "missing_pair",
                "detail": str(exc),
            })
            continue

        b0 = _clamp_bbox_to_image(f0["bbox"], w0, h0, min_side_px=min_roi_side_px)
        b15 = _clamp_bbox_to_image(f15["bbox"], w15, h15, min_side_px=min_roi_side_px)
        if b0 is None or b15 is None:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "invalid_roi_out_of_bounds",
                "category": "invalid_roi",
                "detail": f"b0={f0['bbox']} ({w0}x{h0}), b15={f15['bbox']} ({w15}x{h15})",
            })
            continue

        try:
            sha0, _, _ = pixel_content_hash(p0, bbox=b0)
            sha15, _, _ = pixel_content_hash(p15, bbox=b15)
        except Exception as exc:
            exclusions.append({
                "track_id": tid,
                "class_id": -1,
                "reason": "unreadable_image",
                "category": "missing_pair",
                "detail": str(exc),
            })
            continue

        area0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
        area15 = (b15[2] - b15[0]) * (b15[3] - b15[1])
        candidate_rows.append({
            "class_name": str(f0["tag"]),
            "track_id": tid,
            "frame0": rel0,
            "frame15": rel15,
            "f0_x1": float(b0[0]),
            "f0_y1": float(b0[1]),
            "f0_x2": float(b0[2]),
            "f0_y2": float(b0[3]),
            "f15_x1": float(b15[0]),
            "f15_y1": float(b15[1]),
            "f15_x2": float(b15[2]),
            "f15_y2": float(b15[3]),
            "frame0_num": int(f0["frame_num"]),
            "frame15_num": int(f15["frame_num"]),
            "frame_gap": int(gap),
            "log_roi_area": float(np.log(area0)),
            "log_roi_area_f15": float(np.log(area15)),
            "roi_source": LISA_SIGN_ROI_SOURCE if dataset_name == "lisa_sign" else LISA_LIGHT_ROI_SOURCE,
            "frame0_width": int(w0),
            "frame0_height": int(h0),
            "log_crop_area": float(np.log(float(w0) * float(h0))),
            "frame0_pixel_sha": sha0,
            "frame15_pixel_sha": sha15,
            "origin_file": str(entry["origin_file"]),
            "origin_track": str(entry["origin_track"]),
            "lighting_condition": str(entry["lighting_condition"]),
            "source_split": str(entry["source_split"]),
        })

    cand_df = pd.DataFrame(candidate_rows)
    if cand_df.empty:
        excl_counts: dict[str, int] = {}
        for ex in exclusions:
            r = str(ex.get("reason", "unknown"))
            excl_counts[r] = excl_counts.get(r, 0) + 1
        top_excl = sorted(excl_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        raise ValueError(
            f"No valid tracks extracted for {dataset_name} under {root} "
            f"(csvs={len(csv_records)}, rows={total_csv_rows}, tracks={len(tracks)}, top_exclusions={top_excl})"
        )

    tag_counts = cand_df["class_name"].value_counts().to_dict()
    kept_tags = sorted(t for t, cnt in tag_counts.items() if int(cnt) >= min_tracks_per_class)
    if len(kept_tags) < 2:
        raise ValueError(
            f"Fewer than 2 classes retained with >= {min_tracks_per_class} tracks under {root}: {tag_counts}"
        )

    class_to_id = {name: idx for idx, name in enumerate(kept_tags)}
    raw_class_tracks: dict[int, set[str]] = {idx: set() for idx in range(len(kept_tags))}
    kept_rows = []
    for row in cand_df.to_dict("records"):
        cname = row["class_name"]
        if cname not in class_to_id:
            exclusions.append({
                "track_id": row["track_id"],
                "class_id": -1,
                "reason": "rare_class_below_min_tracks",
                "category": "rare_class_filtered",
                "detail": f"class={cname}, count={tag_counts.get(cname, 0)} < {min_tracks_per_class}",
            })
            continue
        cid = class_to_id[cname]
        row["class_id"] = int(cid)
        raw_class_tracks[cid].add(row["track_id"])
        kept_rows.append(row)

    col_order = [
        "class_id", "class_name", "track_id", "frame0", "frame15",
        "f0_x1", "f0_y1", "f0_x2", "f0_y2", "f15_x1", "f15_y1", "f15_x2", "f15_y2",
        "frame0_num", "frame15_num", "frame_gap", "log_roi_area", "log_roi_area_f15",
        "roi_source", "frame0_width", "frame0_height", "log_crop_area",
        "frame0_pixel_sha", "frame15_pixel_sha", "origin_file", "origin_track",
        "lighting_condition", "source_split",
    ]
    pre_dedup_df = pd.DataFrame(kept_rows)[col_order].sort_values("track_id").reset_index(drop=True)
    pre_excl_df = pd.DataFrame(exclusions, columns=["track_id", "class_id", "reason", "category", "detail"])

    scan_meta = {
        "dataset": dataset_name,
        "train_csv_rows": int(total_csv_rows),
        "train_csv_sha256": dataset_data_sha(root, dataset_name, cfg),
        "source_csv_count": int(len(csv_records)),
        "source_csv_files": [rel for _, rel in csv_records],
        "raw_class_tracks": raw_class_tracks,
        "raw_tag_annotation_counts": {str(k): int(v) for k, v in sorted(raw_tag_counts.items())},
        "class_mapping": {str(idx): name for name, idx in class_to_id.items()},
        "num_classes": int(len(kept_tags)),
        "min_tracks_per_class": int(min_tracks_per_class),
        "frame_num_source_counts": frame_num_source_counts,
    }
    if dataset_name == "lisa_light":
        has_ot = assoc_summary["origin_track_tracks"] > 0
        has_geo = assoc_summary["geometric_iou_tracks"] > 0
        if has_ot and has_geo:
            assoc_mode = "mixed"
        elif has_geo:
            assoc_mode = "geometric_iou"
        else:
            assoc_mode = "origin_track"
        scan_meta["track_association_mode"] = assoc_mode
        scan_meta["track_association_summary"] = assoc_summary
    return pre_dedup_df, pre_excl_df.reset_index(drop=True), scan_meta


def scan_lisa_sign_tracks_pre_dedup(root: Path, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Scan LISA Traffic Sign full-frame CSV annotations BEFORE ROI pixel deduplication."""
    root = lisa_sign_root(root)
    csvs = _discover_unique_csvs(_find_lisa_sign_csvs(root), root)
    if not csvs:
        raise ValueError(f"No LISA Traffic Sign annotation CSVs found under {root}")
    return _scan_lisa_common(root, csvs, cfg, dataset_name="lisa_sign")


def scan_lisa_light_tracks_pre_dedup(root: Path, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Scan LISA Traffic Light full-frame CSV annotations BEFORE ROI pixel deduplication."""
    l_cfg = (cfg or {}).get("lisa", {})
    ann_mode = str(l_cfg.get("annotation_mode", "box"))
    root = lisa_light_root(root, annotation_mode=ann_mode)
    csvs = _discover_unique_csvs(_find_lisa_light_csvs(root, annotation_mode=ann_mode), root)
    if not csvs:
        raise ValueError(f"No LISA Traffic Light annotation CSVs found under {root}")
    return _scan_lisa_common(root, csvs, cfg, dataset_name="lisa_light")


def _draw_sign_patch(draw: ImageDraw.ImageDraw, cls_idx: int, box: tuple[int, int, int, int], rng: np.random.Generator, blur_bias: bool = False):
    x1, y1, x2, y2 = box
    palette = [
        (210, 40, 40),
        (230, 190, 30),
        (235, 235, 235),
        (40, 120, 215),
        (225, 110, 30),
    ]
    col = palette[cls_idx % len(palette)]
    if blur_bias:
        col = tuple(int(max(0, min(255, c * 0.85 + rng.integers(-10, 10)))) for c in col)
    draw.rectangle([x1, y1, x2, y2], fill=col, outline=(20, 20, 20), width=1)
    mx = (x1 + x2) // 2
    my = (y1 + y2) // 2
    r = max(2, min(x2 - x1, y2 - y1) // 4)
    inner = (245, 245, 245) if cls_idx % 2 == 0 else (25, 25, 25)
    if cls_idx % 3 == 0:
        draw.ellipse([mx - r, my - r, mx + r, my + r], fill=inner)
    elif cls_idx % 3 == 1:
        draw.polygon([(mx, my - r), (mx - r, my + r), (mx + r, my + r)], fill=inner)
    else:
        draw.rectangle([mx - r, my - max(1, r // 2), mx + r, my + max(1, r // 2)], fill=inner)


def create_synthetic_lisa_sign_dataset(
    dest_dir: Path,
    n_classes: int = 4,
    tracks_per_class: int = 16,
    seed: int = 17,
) -> dict:
    """Create a synthetic full-frame LISA Traffic Sign dataset with allAnnotations.csv and edge cases."""
    dest_dir = Path(dest_dir)
    if (dest_dir / "allAnnotations.csv").is_file():
        return {"data_root": dest_dir, "reused": True}

    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "vid0").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    tag_names = ["stop", "yield", "speedLimit35", "keepRight", "pedestrianCrossing", "signalAhead"][:n_classes]
    W, H = 160, 120
    rows = []

    # Include two distinct signs in the SAME full frame for track 0 of class 0 and class 1.
    shared_frame0 = "vid0/shared_f0.png"
    shared_frame15 = "vid0/shared_f15.png"
    im_sh0 = Image.new("RGB", (W, H), (110, 130, 145))
    im_sh15 = Image.new("RGB", (W, H), (112, 132, 148))
    d_sh0 = ImageDraw.Draw(im_sh0)
    d_sh15 = ImageDraw.Draw(im_sh15)
    _draw_sign_patch(d_sh0, 0, (14, 18, 32, 36), rng)
    _draw_sign_patch(d_sh15, 0, (10, 14, 42, 46), rng)
    _draw_sign_patch(d_sh0, 1, (104, 22, 124, 42), rng)
    _draw_sign_patch(d_sh15, 1, (98, 18, 132, 52), rng)
    im_sh0.save(dest_dir / shared_frame0)
    im_sh15.save(dest_dir / shared_frame15)

    for c_idx, cname in enumerate(tag_names):
        for trk in range(tracks_per_class):
            trk_name = f"{cname}_{trk:03d}.avi"
            if trk == 0 and c_idx in (0, 1):
                b0 = (14, 18, 32, 36) if c_idx == 0 else (104, 22, 124, 42)
                b15 = (10, 14, 42, 46) if c_idx == 0 else (98, 18, 132, 52)
                rows.append((shared_frame0, cname, *b0, "0,0", "vid0/vid_cmp0.avi", 10, trk_name, 0))
                rows.append((shared_frame15, cname, *b15, "0,0", "vid0/vid_cmp0.avi", 20, trk_name, 10))
                continue

            sz0 = int(12 + ((c_idx * 5 + trk * 3) % 18))
            sz15 = min(48, sz0 + int(6 + (trk % 6)))
            x1_0 = int(10 + (trk * 9 + c_idx * 7) % (W - sz15 - 20))
            y1_0 = int(10 + (trk * 7 + c_idx * 11) % (H - sz15 - 20))
            b0 = (x1_0, y1_0, x1_0 + sz0, y1_0 + sz0)
            b15 = (max(2, x1_0 - 2), max(2, y1_0 - 2), min(W - 2, x1_0 - 2 + sz15), min(H - 2, y1_0 - 2 + sz15))

            for f_num, fn_rel, box in [
                (0, f"vid0/{cname}_{trk:03d}_00.png", b0),
                (10, f"vid0/{cname}_{trk:03d}_10.png", b15),
            ]:
                bg = tuple(int(v) for v in rng.integers(80, 145, size=3))
                im = Image.new("RGB", (W, H), bg)
                _draw_sign_patch(ImageDraw.Draw(im), c_idx, box, rng)
                im.save(dest_dir / fn_rel)
                rows.append((fn_rel, cname, *box, "0,0", "vid0/vid_cmp0.avi", 100 + trk * 20 + f_num, trk_name, f_num))

    # Edge cases:
    # 1. On another road (excluded)
    rows.append((shared_frame0, "stop", 50, 50, 70, 70, "0,1", "vid0/vid_cmp0.avi", 900, "other_road.avi", 0))
    rows.append((shared_frame15, "stop", 48, 48, 76, 76, "0,1", "vid0/vid_cmp0.avi", 910, "other_road.avi", 10))
    # 2. Rare class (< min_tracks_per_class)
    for r_idx in range(2):
        for f_num in (0, 10):
            fn_r = f"vid0/rare_{r_idx}_{f_num}.png"
            im_r = Image.new("RGB", (W, H), (90, 90, 90))
            _draw_sign_patch(ImageDraw.Draw(im_r), 4, (30, 30, 50, 50), rng)
            im_r.save(dest_dir / fn_r)
            rows.append((fn_r, "rareSign", 30, 30, 50, 50, "0,0", "vid0/vid_cmp0.avi", 950 + r_idx * 20 + f_num, f"rare_{r_idx}.avi", f_num))
    # 3. Missing image file
    rows.append(("vid0/missing_00.png", "stop", 20, 20, 40, 40, "0,0", "vid0/vid_cmp0.avi", 990, "missing.avi", 0))
    rows.append(("vid0/missing_10.png", "stop", 20, 20, 45, 45, "0,0", "vid0/vid_cmp0.avi", 1000, "missing.avi", 10))

    cols = [
        "Filename", "Annotation tag", "Upper left corner X", "Upper left corner Y",
        "Lower right corner X", "Lower right corner Y", "Occluded,On another road",
        "Origin file", "Origin frame number", "Origin track", "Origin track frame number",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(dest_dir / "allAnnotations.csv", sep=";", index=False)
    return {"data_root": dest_dir, "reused": False}


def _draw_light_patch(draw: ImageDraw.ImageDraw, cls_name: str, box: tuple[int, int, int, int], lighting: str):
    x1, y1, x2, y2 = box
    housing = (30, 30, 35) if lighting == "day" else (12, 12, 18)
    draw.rectangle([x1, y1, x2, y2], fill=housing, outline=(80, 80, 80), width=1)
    cx = (x1 + x2) // 2
    h = max(6, y2 - y1)
    r = max(2, min((x2 - x1) // 3, h // 7))
    if "stop" in cls_name:
        cy, col = y1 + h // 5, (245, 40, 40)
    elif "warning" in cls_name:
        cy, col = y1 + h // 2, (245, 210, 30)
    else:
        cy, col = y1 + (4 * h) // 5, (40, 235, 90)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)


def create_synthetic_lisa_light_dataset(
    dest_dir: Path,
    tracks_per_clip_per_class: int = 5,
    seed: int = 17,
) -> dict:
    """Create a synthetic full-frame LISA Traffic Light dataset with dayTrain + nightTrain clips."""
    dest_dir = Path(dest_dir)
    if list(dest_dir.rglob("frameAnnotationsBOX.csv")):
        return {"data_root": dest_dir, "reused": True}

    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    W, H = 160, 120
    classes = ["go", "stop", "warning"]
    clips = [
        ("dayTrain", "dayClip1", "day"),
        ("dayTrain", "dayClip2", "day"),
        ("dayTrain", "dayClip3", "day"),
        ("nightTrain", "nightClip1", "night"),
        ("nightTrain", "nightClip2", "night"),
        ("nightTrain", "nightClip3", "night"),
    ]
    cols = [
        "Filename", "Annotation tag", "Upper left corner X", "Upper left corner Y",
        "Lower right corner X", "Lower right corner Y",
        "Origin file", "Origin frame number", "Origin track", "Origin track frame number",
    ]

    for split_dir, clip_name, lighting in clips:
        frames_dir = dest_dir / split_dir / clip_name / "frames"
        ann_dir = dest_dir / "Annotations" / split_dir / clip_name
        frames_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        clip_rows = []
        bg_base = (120, 135, 145) if lighting == "day" else (18, 22, 32)
        fn_prefix = "dayTraining" if lighting == "day" else "nightTraining"

        for c_idx, cname in enumerate(classes):
            for trk in range(tracks_per_clip_per_class):
                trk_id = f"{clip_name}_{cname}_{trk:02d}"
                w0 = int(10 + ((c_idx * 3 + trk * 4) % 10))
                h0 = int(w0 * 2)
                w15 = int(w0 + 6 + (trk % 4))
                h15 = int(w15 * 2)
                x1_0 = int(15 + (trk * 23 + c_idx * 31) % (W - w15 - 25))
                y1_0 = int(10 + (trk * 13 + c_idx * 17) % (H - h15 - 20))
                b0 = (x1_0, y1_0, x1_0 + w0, y1_0 + h0)
                b15 = (max(2, x1_0 - 2), max(2, y1_0 - 2), min(W - 2, x1_0 - 2 + w15), min(H - 2, y1_0 - 2 + h15))

                for f_num, box in [(0, b0), (15, b15)]:
                    img_name = f"{clip_name}--{c_idx}_{trk}_{f_num:05d}.jpg"
                    bg = tuple(int(max(0, min(255, v + rng.integers(-8, 9)))) for v in bg_base)
                    im = Image.new("RGB", (W, H), bg)
                    _draw_light_patch(ImageDraw.Draw(im), cname, box, lighting)
                    im.save(frames_dir / img_name)
                    # Deliberately exercise Kaggle's dayTraining/ filename prefix quirk.
                    clip_rows.append((
                        f"{fn_prefix}/{img_name}", cname, *box,
                        f"{split_dir}/{clip_name}", f_num, trk_id, f_num,
                    ))

        # Add one state-transition track in dayClip1 (must be excluded).
        if clip_name == "dayClip1":
            for f_num, tag_tr in [(0, "go"), (15, "warning")]:
                img_name = f"{clip_name}--transition_{f_num:05d}.jpg"
                im = Image.new("RGB", (W, H), bg_base)
                _draw_light_patch(ImageDraw.Draw(im), tag_tr, (50, 20, 68, 56), "day")
                im.save(frames_dir / img_name)
                clip_rows.append((
                    f"dayTraining/{img_name}", tag_tr, 50, 20, 68, 56,
                    f"{split_dir}/{clip_name}", f_num, "transition_track", f_num,
                ))

        df_clip = pd.DataFrame(clip_rows, columns=cols)
        df_clip.to_csv(ann_dir / "frameAnnotationsBOX.csv", sep=";", index=False)
        # Write a duplicate copy in clip folder to verify CSV deduplication.
        df_clip.to_csv(dest_dir / split_dir / clip_name / "frameAnnotationsBOX.csv", sep=";", index=False)

    return {"data_root": dest_dir, "reused": False}
