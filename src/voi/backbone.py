import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import ColorJitter, Compose, Normalize, RandomAffine, ToTensor

from .data import digest, file_hash, quality, read_image


def transform(cfg):
    return Compose([ToTensor(), Normalize(cfg["normalize_mean"], cfg["normalize_std"])])


def train_transform(cfg):
    if not cfg.get("train_augment", False):
        return transform(cfg)
    return Compose([
        RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        ToTensor(),
        Normalize(cfg["normalize_mean"], cfg["normalize_std"]),
    ])


class Frames(Dataset):
    def __init__(self, root, paths, labels, mode, cfg, with_quality=False, log_roi_areas=None, augment=False):
        self.root, self.paths, self.labels = root, list(paths), list(labels)
        self.mode, self.cfg = mode, cfg
        self.convert = train_transform(cfg) if augment else transform(cfg)
        self.with_quality = with_quality
        self.log_roi_areas = None if log_roi_areas is None else list(log_roi_areas)
        self.window = int(cfg.get("local_contrast_window", 7))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = read_image(self.root / self.paths[index], self.mode, self.cfg)
        if self.with_quality:
            roi = 0.0 if self.log_roi_areas is None else self.log_roi_areas[index]
            feat = quality(img, roi, self.window)
        else:
            feat = 0.0
        return self.convert(img), self.labels[index], feat


def make_model(cfg, pretrained):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 43)
    return model


def checkpoint_meta(cfg, split_key, seed):
    keys = ["crop", "normalize_mean", "normalize_std", "image_size", "fusion"]
    return {"architecture": "resnet18", "classes": 43, "split_sha": split_key, "seed": seed,
            **{k: cfg[k] for k in keys}}


def _split_train_val(train, seed, val_fraction):
    rng = np.random.default_rng(seed)
    val_indices = []
    for _, group in train.groupby("class_id"):
        if len(group) < 2:
            continue
        ids = rng.permutation(group.index)
        n_val = min(len(ids) - 1, max(1, round(len(ids) * val_fraction)))
        val_indices.extend(ids[:n_val].tolist())
    val_mask = train.index.isin(val_indices)
    return train[~val_mask].reset_index(drop=True), train[val_mask].reset_index(drop=True)


def _eval_loss(model, loader, device, use_amp):
    total_loss = 0.0
    total_items = 0
    model.eval()
    with torch.inference_mode():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = nn.functional.cross_entropy(model(x), y, reduction="sum")
            total_loss += float(loss.item())
            total_items += int(y.size(0))
    return total_loss / max(1, total_items)


def prepare_model(root, table, cfg, seed, split_key, device, folder, external, progress):
    meta = checkpoint_meta(cfg, split_key, seed)
    recipe_keys = ("epochs", "early_stopping_patience", "learning_rate", "weight_decay",
                   "batch_size", "imagenet", "amp", "train_val_fraction")
    recipe_cfg = {k: cfg[k] for k in recipe_keys}
    recipe_cfg["train_augment"] = bool(cfg.get("train_augment", False))
    recipe_cfg["label_smoothing"] = float(cfg.get("label_smoothing", 0.0))
    recipe = digest(recipe_cfg)
    local = folder / f"resnet18-{digest([meta, recipe])}.pt"
    external_path = Path(external) / f"seed-{seed}.pt" if external else None
    path = external_path if external_path and external_path.exists() else local
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("meta") != meta:
            raise ValueError(f"Incompatible checkpoint metadata: {path}")
        model = make_model(cfg, False)
        model.load_state_dict(state["state_dict"], strict=True)
        train_stats = dict(state.get("train_stats", {}))
    else:
        torch.manual_seed(seed)
        model = make_model(cfg, cfg["imagenet"]).to(device)
        train = table[table.split.eq("train")]
        tr_fit, tr_val = _split_train_val(train, seed, cfg["train_val_fraction"])
        fit_frames = Frames(root, [*tr_fit.frame0, *tr_fit.frame15], list(tr_fit.class_id) * 2,
                            "clean", cfg, augment=bool(cfg.get("train_augment", False)))
        fit_loader = DataLoader(fit_frames, batch_size=cfg["batch_size"], shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
        label_smoothing = float(cfg.get("label_smoothing", 0.0))
        val_loader = None
        if len(tr_val) > 0:
            val_frames = Frames(root, [*tr_val.frame0, *tr_val.frame15], list(tr_val.class_id) * 2, "clean", cfg)
            val_loader = DataLoader(val_frames, batch_size=cfg["batch_size"], shuffle=False)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        use_amp = bool(cfg.get("amp", True) and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        best_val_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0
        epochs_ran = 0
        patience = int(cfg["early_stopping_patience"])
        start = time.monotonic()
        for epoch in range(cfg["epochs"]):
            model.train()
            for x, y, _ in fit_loader:
                progress(None, 0)
                opt.zero_grad(set_to_none=True)
                x, y = x.to(device), y.to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", enabled=True):
                        loss = nn.functional.cross_entropy(model(x), y, label_smoothing=label_smoothing)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss = nn.functional.cross_entropy(model(x), y, label_smoothing=label_smoothing)
                    loss.backward()
                    opt.step()
            scheduler.step()
            epochs_ran = epoch + 1
            if val_loader is not None:
                val_loss = _eval_loss(model, val_loader, device, use_amp)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            sync(device)
            remaining = (time.monotonic() - start) / (epoch + 1) * (cfg["epochs"] - epoch - 1)
            progress(f"epoch {epoch + 1}/{cfg['epochs']}", remaining)
            if val_loader is not None and stale >= patience:
                break
        model.load_state_dict(best_state, strict=True)
        train_seconds = float(time.monotonic() - start)
        peak_vram_mb = (float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                        if device.type == "cuda" else 0.0)
        train_stats = {
            "epochs_ran": int(epochs_ran),
            "best_val_loss": None if not np.isfinite(best_val_loss) else float(best_val_loss),
            "train_seconds": train_seconds,
            "peak_vram_mb": peak_vram_mb,
        }
        tmp = local.with_suffix(".tmp")
        torch.save({"meta": meta, "state_dict": best_state, "train_stats": train_stats}, tmp)
        os.replace(tmp, local)
    return model.to(device).eval(), file_hash(path), path, train_stats


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def cached_frames(root, table, model, device, cfg, folder, identity, frame, mode, check_time):
    key = digest([identity, frame, mode])
    path = folder / f"{key}.npz"
    expected = (len(table), 43)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["key"]) == key and data["logits"].shape == expected:
                return data["logits"], data["q"]
        raise ValueError(f"Invalid cache {path}")
    roi_areas = table.log_roi_area.to_numpy() if frame == 0 else None
    ds = Frames(root, table[f"frame{frame}"], table.class_id, mode, cfg,
                with_quality=frame == 0, log_roi_areas=roi_areas)
    logits, q = [], []
    for x, _, features in DataLoader(ds, batch_size=1):
        check_time()
        logits.append(model(x.to(device)).cpu().numpy())
        q.append(features.numpy())
    logits, q = np.concatenate(logits), np.concatenate(q)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, key=key, logits=logits, q=q)
    os.replace(tmp, path)
    return logits, q


def _fold_recipe_cfg(cfg: dict) -> dict:
    recipe_keys = (
        "epochs", "early_stopping_patience", "learning_rate", "weight_decay",
        "batch_size", "imagenet", "amp", "train_val_fraction",
    )
    recipe_cfg = {k: cfg[k] for k in recipe_keys}
    recipe_cfg["train_augment"] = bool(cfg.get("train_augment", False))
    recipe_cfg["label_smoothing"] = float(cfg.get("label_smoothing", 0.0))
    return recipe_cfg


def fold_checkpoint_meta(
    cfg: dict,
    fold_id: int,
    seed: int,
    train_ids,
    val_ids,
    code_sha: str,
    config_sha: str,
    data_sha: str,
) -> dict:
    """Bind fold checkpoint identity to fold, train/val IDs, recipe, preprocessing, code, and data."""
    p_cfg = cfg.get("proposal", cfg)
    return {
        "architecture": "resnet18",
        "classes": 43,
        "fold": int(fold_id),
        "seed": int(seed),
        "train_ids_sha": digest(sorted(str(t) for t in train_ids)),
        "val_ids_sha": digest(sorted(str(t) for t in val_ids)),
        "frames_used": ["frame0_clean", "frame15_clean"],
        "crop": cfg["crop"],
        "normalize_mean": list(cfg["normalize_mean"]),
        "normalize_std": list(cfg["normalize_std"]),
        "image_size": int(cfg["image_size"]),
        "fusion": str(p_cfg.get("primary_fusion", cfg.get("fusion", "mean"))),
        "recipe_sha": digest(_fold_recipe_cfg(cfg)),
        "code_sha": str(code_sha),
        "config_sha": str(config_sha),
        "data_sha": str(data_sha),
    }


def prepare_fold_model(
    root: Path,
    tr_fit,
    tr_val,
    cfg: dict,
    fold_id: int,
    seed: int,
    meta: dict,
    device: torch.device,
    folder: Path,
    progress,
):
    """Train or resume a single fold ResNet-18 backbone strictly validating fold/train/val/recipe metadata."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checkpoint.pt"

    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("meta") != meta:
            raise ValueError(
                f"Incompatible fold checkpoint metadata at {path} for fold={fold_id}; "
                "refusing to reuse checkpoint from another fold, pilot, split, or recipe."
            )
        model = make_model(cfg, False)
        model.load_state_dict(state["state_dict"], strict=True)
        train_stats = dict(state.get("train_stats", {}))
    else:
        torch.manual_seed(int(seed))
        model = make_model(cfg, bool(cfg["imagenet"])).to(device)
        fit_frames = Frames(
            root,
            [*tr_fit.frame0, *tr_fit.frame15],
            list(tr_fit.class_id) * 2,
            "clean",
            cfg,
            augment=bool(cfg.get("train_augment", False)),
        )
        fit_loader = DataLoader(
            fit_frames,
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            generator=torch.Generator().manual_seed(int(seed) + int(fold_id)),
        )
        label_smoothing = float(cfg.get("label_smoothing", 0.0))
        val_loader = None
        if len(tr_val) > 0:
            val_frames = Frames(
                root,
                [*tr_val.frame0, *tr_val.frame15],
                list(tr_val.class_id) * 2,
                "clean",
                cfg,
            )
            val_loader = DataLoader(val_frames, batch_size=int(cfg["batch_size"]), shuffle=False)

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        epochs_max = int(cfg["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_max)
        use_amp = bool(cfg.get("amp", True) and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_val_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0
        epochs_ran = 0
        patience = int(cfg["early_stopping_patience"])
        start = time.monotonic()

        for epoch in range(epochs_max):
            model.train()
            for x, y, _ in fit_loader:
                progress(None, 0)
                opt.zero_grad(set_to_none=True)
                x, y = x.to(device), y.to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", enabled=True):
                        loss = nn.functional.cross_entropy(model(x), y, label_smoothing=label_smoothing)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss = nn.functional.cross_entropy(model(x), y, label_smoothing=label_smoothing)
                    loss.backward()
                    opt.step()
            scheduler.step()
            epochs_ran = epoch + 1
            if val_loader is not None:
                val_loss = _eval_loss(model, val_loader, device, use_amp)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            sync(device)
            remaining = (time.monotonic() - start) / (epoch + 1) * (epochs_max - epoch - 1)
            progress(f"fold {fold_id} epoch {epoch + 1}/{epochs_max}", remaining)
            if val_loader is not None and stale >= patience:
                break

        model.load_state_dict(best_state, strict=True)
        train_seconds = float(time.monotonic() - start)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
            if device.type == "cuda" else 0.0
        )
        train_stats = {
            "fold": int(fold_id),
            "seed": int(seed),
            "n_backbone_train_tracks": int(len(tr_fit)),
            "n_backbone_val_tracks": int(len(tr_val)),
            "epochs_ran": int(epochs_ran),
            "best_val_loss": None if not np.isfinite(best_val_loss) else float(best_val_loss),
            "train_seconds": train_seconds,
            "seconds_per_epoch": float(train_seconds / max(1, epochs_ran)),
            "peak_vram_mb": peak_vram_mb,
        }
        tmp = path.with_suffix(".tmp")
        torch.save({"meta": meta, "state_dict": best_state, "train_stats": train_stats}, tmp)
        os.replace(tmp, path)

    return model.to(device).eval(), file_hash(path), path, train_stats


def validate_fold_cache_file(
    path: Path,
    expected_key: str,
    expected_fold: int,
    expected_row_order_sha: str,
    n_rows: int,
):
    """Load and strictly verify fold cache identity (key, fold, row order, shape, finiteness)."""
    with np.load(path, allow_pickle=False) as data:
        if "key" not in data or "fold" not in data or "row_order_sha" not in data or "logits" not in data:
            raise ValueError(f"Missing fold identity fields in cache {path}")
        if str(data["key"]) != str(expected_key):
            raise ValueError(f"Cache key mismatch in {path}")
        if int(data["fold"]) != int(expected_fold):
            raise ValueError(f"Cache fold mismatch in {path}: {int(data['fold'])} != {int(expected_fold)}")
        if str(data["row_order_sha"]) != str(expected_row_order_sha):
            raise ValueError(f"Cache row_order_sha mismatch in {path}")
        logits = np.asarray(data["logits"], dtype=np.float32)
        q = np.asarray(data["q"], dtype=np.float64) if "q" in data else np.zeros((n_rows, 3), dtype=np.float64)
    if logits.shape != (int(n_rows), 43) or not np.all(np.isfinite(logits)):
        raise ValueError(f"Invalid cached logits shape/values in {path}: {logits.shape}")
    return logits, q


@torch.inference_mode()
def cached_fold_frames(
    root: Path,
    table,
    model,
    device: torch.device,
    cfg: dict,
    folder: Path,
    identity: dict,
    fold_id: int,
    frame: int,
    mode: str,
    check_time,
    with_quality: bool = False,
):
    """Cache logits per (frame, corruption) bound strictly to fold, checkpoint, config, data, and row order."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    row_order_sha = digest(table[["track_id", "frame0", "frame15"]].to_dict("records"))
    key = digest([identity, int(fold_id), row_order_sha, int(frame), str(mode), bool(with_quality)])
    path = folder / f"f{int(fold_id)}_frame{int(frame)}_{mode}_{key[:16]}.npz"
    if path.exists():
        return validate_fold_cache_file(path, key, int(fold_id), row_order_sha, len(table))

    roi_areas = table.log_roi_area.to_numpy() if (with_quality and int(frame) == 0) else None
    ds = Frames(
        root,
        table[f"frame{int(frame)}"],
        table.class_id,
        str(mode),
        cfg,
        with_quality=bool(with_quality and int(frame) == 0),
        log_roi_areas=roi_areas,
    )
    logits, q = [], []
    for x, _, features in DataLoader(ds, batch_size=64, shuffle=False):
        check_time()
        logits.append(model(x.to(device)).cpu().numpy())
        if with_quality and int(frame) == 0:
            q.append(features.numpy())
    logits_arr = np.concatenate(logits).astype(np.float32)
    q_arr = np.concatenate(q).astype(np.float64) if q else np.zeros((len(table), 3), dtype=np.float64)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        key=key,
        fold=np.int64(int(fold_id)),
        row_order_sha=row_order_sha,
        logits=logits_arr,
        q=q_arr,
    )
    os.replace(tmp, path)
    return logits_arr, q_arr
