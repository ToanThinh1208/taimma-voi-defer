"""Logit-level fusion operators and leak-free dev_cal temperature tuning."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FUSION_MODES = ("mean", "max_conf", "conf_weighted", "entropy_weighted")
TAU_MODES = ("conf_weighted", "entropy_weighted")


def fuse_logits(z0: torch.Tensor, z15: torch.Tensor, mode: str = "mean", tau: float = 2.0) -> torch.Tensor:
    """Fuse frame-0 and frame-15 logits under mean or uncertainty-weighted rules."""
    if mode == "mean":
        return 0.5 * (z0 + z15)

    p0 = F.softmax(z0, dim=-1)
    p15 = F.softmax(z15, dim=-1)

    if mode == "max_conf":
        c0 = p0.max(dim=-1, keepdim=True).values
        c15 = p15.max(dim=-1, keepdim=True).values
        return torch.where(c0 >= c15, z0, z15)

    if mode == "conf_weighted":
        c0 = p0.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
        c15 = p15.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
        w0 = c0 ** tau
        w15 = c15 ** tau
        return (w0 * z0 + w15 * z15) / (w0 + w15)

    if mode == "entropy_weighted":
        num_classes = z0.shape[-1]
        log_c = torch.log(torch.tensor(num_classes, device=z0.device, dtype=z0.dtype))
        h0 = -(p0 * p0.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / log_c
        h15 = -(p15 * p15.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / log_c
        w0 = torch.exp(-tau * h0)
        w15 = torch.exp(-tau * h15)
        return (w0 * z0 + w15 * z15) / (w0 + w15)

    raise ValueError(f"Unknown fusion mode: {mode}")


def fuse_logits_np(z0: np.ndarray, z15: np.ndarray, mode: str = "mean", tau: float = 2.0) -> np.ndarray:
    """NumPy wrapper over float32 fuse_logits so online and cached replay match bit-for-bit."""
    t0 = torch.as_tensor(np.asarray(z0, dtype=np.float32))
    t15 = torch.as_tensor(np.asarray(z15, dtype=np.float32))
    with torch.no_grad():
        out = fuse_logits(t0, t15, mode=mode, tau=float(tau))
    return out.numpy()


def tune_fusion_tau(table, cache, conditions, tau_grid, defer_budget=0.10, scope="always_both"):
    """Select and lock one tau* per temperature-parameterized fusion mode using dev_cal only."""
    from .routers import _budget_mask, cheap

    if scope not in ("always_both", "conf_budget"):
        raise ValueError(f"Unknown tau_tune_scope: {scope}")
    taus = [float(t) for t in (tau_grid or [2.0])]

    mask = table.split.eq("dev_cal").to_numpy()
    cal_table = table[mask]
    if len(cal_table) == 0:
        raise ValueError("dev_cal split is empty; cannot tune fusion tau")

    z0_list, z15_list, y_list, id_list = [], [], [], []
    y_cal = cal_table.class_id.to_numpy(dtype=np.int64)
    ids_cal = cal_table.track_id.to_numpy()
    for _, (m0, m15) in conditions.items():
        l0, _ = cache[0, m0]
        l15, _ = cache[15, m15]
        z0_list.append(np.asarray(l0, dtype=np.float32)[mask])
        z15_list.append(np.asarray(l15, dtype=np.float32)[mask])
        y_list.append(y_cal)
        id_list.append(ids_cal)

    z0_all = np.concatenate(z0_list, axis=0)
    z15_all = np.concatenate(z15_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    ids_all = np.concatenate(id_list, axis=0)

    p0_all = z0_all.argmax(axis=1)
    conf_all = cheap(z0_all)[:, 0]
    n_rows = len(y_all)
    k_def = min(n_rows, max(1, int(round(n_rows * float(defer_budget))))) if n_rows else 0
    conf_mask = _budget_mask(-conf_all, ids_all, k_def)

    locked_taus = {"mean": 1.0, "max_conf": 1.0}
    records = []
    y_tensor = torch.as_tensor(y_all, dtype=torch.long)

    for mode in TAU_MODES:
        best_key = None
        best_tau = taus[0]
        for tau in taus:
            zf = fuse_logits_np(z0_all, z15_all, mode=mode, tau=tau)
            pf = zf.argmax(axis=1)
            acc_always = float(np.mean(pf == y_all))
            acc_conf = float(np.mean(np.where(conf_mask, pf, p0_all) == y_all))
            acc_def = float(np.mean(pf[conf_mask] == y_all[conf_mask])) if conf_mask.any() else acc_always
            nll = float(F.cross_entropy(torch.as_tensor(zf), y_tensor).item())

            key = (
                (acc_always, acc_conf, -nll)
                if scope == "always_both"
                else (acc_conf, acc_always, -nll)
            )
            if best_key is None or key > best_key:
                best_key = key
                best_tau = float(tau)

            records.append({
                "mode": mode,
                "tau": float(tau),
                "scope": scope,
                "dev_cal_rows": int(n_rows),
                "conf_deferred_rows": int(conf_mask.sum()),
                "acc_always_both": acc_always,
                "acc_conf_budget": acc_conf,
                "acc_deferred_only": acc_def,
                "nll": nll,
                "selected": False,
            })
        locked_taus[mode] = float(best_tau)
        for rec in records:
            if rec["mode"] == mode and rec["tau"] == float(best_tau):
                rec["selected"] = True

    return locked_taus, records
