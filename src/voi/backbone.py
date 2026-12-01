import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, ToTensor

from .data import digest, file_hash, quality, read_image


def transform(cfg):
    return Compose([ToTensor(), Normalize(cfg["normalize_mean"], cfg["normalize_std"])])


class Frames(Dataset):
    def __init__(self, root, paths, labels, mode, cfg, with_quality=False):
        self.root, self.paths, self.labels = root, list(paths), list(labels)
        self.mode, self.cfg, self.convert = mode, cfg, transform(cfg)
        self.with_quality = with_quality

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = read_image(self.root / self.paths[index], self.mode, self.cfg)
        return self.convert(img), self.labels[index], quality(img) if self.with_quality else 0


def make_model(cfg, pretrained):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 43)
    return model


def checkpoint_meta(cfg, split_key, seed):
    keys = ["crop", "normalize_mean", "normalize_std", "image_size", "fusion"]
    return {"architecture": "resnet18", "classes": 43, "split_sha": split_key, "seed": seed,
            **{k: cfg[k] for k in keys}}


def prepare_model(root, table, cfg, seed, split_key, device, folder, external, progress):
    meta = checkpoint_meta(cfg, split_key, seed)
    recipe = digest({k: cfg[k] for k in ("epochs", "learning_rate", "batch_size", "imagenet")})
    local = folder / f"resnet18-{digest([meta, recipe])}.pt"
    external_path = Path(external) / f"seed-{seed}.pt" if external else None
    path = external_path if external_path and external_path.exists() else local
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("meta") != meta:
            raise ValueError(f"Incompatible checkpoint metadata: {path}")
        model = make_model(cfg, False)
        model.load_state_dict(state["state_dict"], strict=True)
    else:
        torch.manual_seed(seed)
        model = make_model(cfg, cfg["imagenet"]).to(device)
        train = table[table.split.eq("train")]
        frames = Frames(root, [*train.frame0, *train.frame15], list(train.class_id) * 2, "clean", cfg)
        loader = DataLoader(frames, batch_size=cfg["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
        model.train()
        start = time.monotonic()
        for epoch in range(cfg["epochs"]):
            for x, y, _ in loader:
                progress(None, 0)
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
                loss.backward()
                opt.step()
            sync(device)
            remaining = (time.monotonic() - start) / (epoch + 1) * (cfg["epochs"] - epoch - 1)
            progress(f"epoch {epoch + 1}/{cfg['epochs']}", remaining)
        tmp = local.with_suffix(".tmp")
        torch.save({"meta": meta, "state_dict": model.state_dict()}, tmp)
        os.replace(tmp, local)
    return model.to(device).eval(), file_hash(path), path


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
    ds = Frames(root, table[f"frame{frame}"], table.class_id, mode, cfg, with_quality=frame == 0)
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
