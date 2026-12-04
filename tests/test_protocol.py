import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torchvision.transforms import ColorJitter, RandomAffine, RandomHorizontalFlip
import yaml

from voi.backbone import train_transform
from voi.benchmark import Online, TrackPaths, evaluate, profile
from voi.benchmark_pipeline import (
    annotate_manifest_eval_role,
    collect_online_table2_logs,
    fit_and_score_seed,
    make_benchmark_config,
    recover_or_build_seed_cache,
    required_frame_mode_pairs,
    verify_or_write_protocol_lock,
)
from voi.data import COLUMNS, CONDITIONS, manifest, quality, read_image
from voi.fixed_budget import (
    budget_k,
    evaluate_fixed_budget,
    select_topk_mask,
    verify_fixed_budget_invariants,
)
from voi.fusion import FUSION_MODES, fuse_logits, fuse_logits_np, tune_fusion_tau
from voi.policies import Rule, budget_rule, calibrate, offline_outcomes, oracle_under_cost_budget
from voi.report import (
    _ci_verdict,
    build_table1_fixed_budget,
    build_table2_online_cost,
    holm_bonferroni,
    paired,
    paired_fixed_budget_bootstrap,
    plot_figure1_paired_diff,
    reports,
    write_paper_summary,
)
from voi.routers import (
    CHEAP, PAID, Routers, _fit_mlp_u, _interact_xq_features, _poly2_features,
    cheap, fit, ridge, ridge_gate, ridge_interact, select_hyperparams, select_zero_cost_routers,
)
from voi.run import run


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value, dtype=float)


def _write_synthetic_gtsrb(root, classes=(0, 1), tracks_per_class=8, size=24):
    rows = []
    rng = np.random.default_rng(123)
    for cls in classes:
        (root / f"Train/{cls}").mkdir(parents=True, exist_ok=True)
        for trk in range(tracks_per_class):
            for frame in (0, 15):
                name = f"Train/{cls}/{cls:05d}_{trk:05d}_{frame:05d}.png"
                pixels = np.full((size, size, 3), 20 if cls == 0 else 220, dtype=np.uint8)
                pixels[:, size // 2, :] = 128 if frame == 0 else (255 if cls == 1 else 0)
                pixels[:4, :4, :] = rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(root / name)
                rows.append((cls, name, 2, 2, size - 2, size - 2))
    df = pd.DataFrame(rows, columns=["ClassId", "Path", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"])
    df.to_csv(root / "Train.csv", index=False)
    return df


class ProtocolTest(unittest.TestCase):
    def test_window_single_confidence_and_ties(self):
        window = Rule("window", family="acquire2", cutoff=-0.25, center=0.5, tie_id="b")
        single = Rule("single", family="acquire2", cutoff=-0.5, tie_id="b")
        conf_rule = Rule("confidence", family="defer1", cutoff=-0.5, tie_id="b")
        for confidence, track, expect in [
            (0.125, "a", False), (0.25, "b", True), (0.5, "z", True),
            (0.75, "a", True), (0.75, "c", False), (0.875, "a", False),
        ]:
            x = np.array([[confidence, 0.1, 0.5]])
            self.assertEqual(window.buy(x, track, None), expect)
        for conf, track, expect in [(0.25, "z", True), (0.5, "b", True), (0.5, "c", False), (0.75, "a", False)]:
            x = np.array([[conf, 0.1, 0.5]])
            self.assertEqual(single.buy(x, track, None), expect)
            self.assertEqual(conf_rule.defer(x, None, 0.0, track, None, False), expect)
        rule = budget_rule("gate", [2, 1, 1], ["a", "b", "b"], 2)
        self.assertEqual((rule.cutoff, rule.tie_id), (2.0, "a"))

    def test_cheap_and_quality_features(self):
        logits = np.array([[4.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
        feats = cheap(logits)
        self.assertEqual(feats.shape, (2, 3))
        self.assertGreater(feats[0, 0], feats[1, 0])
        self.assertAlmostEqual(feats[1, 2], 1.0, places=6)
        self.assertTrue(np.all((feats[:, 2] >= 0.0) & (feats[:, 2] <= 1.0 + 1e-9)))

        cfg = dict(image_size=32, gaussian_radius=1.6, motion_width=5)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "img.png"
            arr = np.zeros((32, 32, 3), dtype=np.uint8)
            arr[::2, ::2, :] = 255
            Image.fromarray(arr).save(p)
            clean_im = read_image(p, "clean", cfg)
            blur_im = read_image(p, "gaussian", cfg)
            q_clean = quality(clean_im, 5.5)
            q_blur = quality(blur_im, 5.5)
            self.assertEqual(q_clean.shape, (3,))
            self.assertEqual(q_clean[0], 5.5)
            self.assertGreater(q_clean[1], q_blur[1])
            self.assertGreater(q_clean[2], q_blur[2])

    def test_manifest_roi_validation_and_four_splits(self):
        cfg = dict(dev_fit_fraction=0.15, dev_cal_fraction=0.15, eval_fraction=0.20,
                   split_seed=1, image_size=16, gaussian_radius=1.6, motion_width=5)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            df = _write_synthetic_gtsrb(root, classes=(0,), tracks_per_class=8, size=16)
            m = manifest(root, cfg)
            self.assertEqual(len(m), 8)
            self.assertEqual(set(m.split), {"train", "dev_fit", "dev_cal", "eval"})
            self.assertTrue(np.allclose(m.log_roi_area, np.log(12 * 12)))

            m_rev = m.iloc[::-1].reset_index(drop=True)
            m_rev.to_csv(root / "old.csv", index=False)
            pd.testing.assert_frame_equal(m_rev, manifest(root, cfg, root / "old.csv"))

            bad = df.copy()
            bad.loc[0, "Roi.X2"] = bad.loc[0, "Roi.X1"]
            bad.to_csv(root / "Train.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Invalid ROI"):
                manifest(root, cfg)

            df.iloc[:-1].to_csv(root / "Train.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Incomplete pair"):
                manifest(root, cfg)

    def test_cross_fit_mlp_u_roi_and_hyperparams(self):
        rng = np.random.default_rng(7)
        n_tracks = 12
        rows = []
        for idx in range(n_tracks):
            rows.append({
                "track_id": f"t_{idx:03d}",
                "condition": "clean_clean",
                "class_id": idx % 2,
                "p0": 0,
                "p15": idx % 2,
                "pf": idx % 2,
                "max_prob": float(rng.uniform(0.4, 0.95)),
                "margin": float(rng.uniform(0.05, 0.6)),
                "norm_entropy": float(rng.uniform(0.1, 0.9)),
                "log_roi_area": float(rng.uniform(4.0, 8.0)),
                "laplacian_var": float(rng.uniform(0.001, 0.05)),
                "local_contrast": float(rng.uniform(0.02, 0.2)),
                "gain": int(idx % 3 == 0),
            })
        df = pd.DataFrame(rows)
        cfg = {
            "folds": 3,
            "ridge_alpha": 1.0,
            "alpha_grid": [0.1, 1.0],
            "cost_per_ms": 0.001,
            "lambda_grid": [0.0005, 0.001],
            "acquire_budget": 0.25,
            "defer_budget": 0.25,
        }
        dev_fit = df.iloc[:8].reset_index(drop=True)
        dev_cal = df.iloc[8:].reset_index(drop=True)
        costs_ms = {"gate": 0.01, "quality": 0.05, "defer": 1.0}
        routers, grid = select_hyperparams(dev_fit, dev_cal, cfg, seed=17, costs_ms=costs_ms)
        self.assertEqual(len(grid), 4)
        off = routers.offline(dev_cal)
        self.assertTrue({"g0", "g1", "g1_roi", "mlp_u", "gate", "v"}.issubset(off.columns))

    def test_oracle_under_confidence_cost_budget(self):
        dev = pd.DataFrame(dict(
            track_id=list("abcd"),
            condition=["clean_clean"] * 4,
            max_prob=[0.5] * 4,
            gate=[2.0, 1.0, 0.0, 0.0],
            v=[1.0, 1.0, -1.0, 0.0],
            gain=[1, 1, 1, 1],
            p0=[0, 0, 0, 0],
            pf=[1, 1, 1, 1],
            class_id=[1, 1, 1, 1],
            d0=[False, False, True, False],
            d1=[True, True, False, False],
        ))
        costs_ms = {"gate": 0.1, "quality": 0.5, "defer": 2.0}
        # Confidence defers on 2 rows -> budget B_conf = 4.0 ms.
        # Base d0 cost = 4*0.1 + 1*2.0 = 2.4 ms. Remaining budget = 1.6 ms.
        # Row c has delta_acc = -1 (excluded); row a & b have delta_cost = 2.5 > 1.6 -> cannot afford.
        conf_mask = np.array([True, True, False, False])
        oracle, z = oracle_under_cost_budget(dev, costs_ms, conf_mask)
        self.assertTrue(oracle["oracle_feasible"])
        self.assertEqual(oracle["dev_acquisitions"], 0)

        # Give Confidence 3 defers (budget = 6.0 ms): remaining = 3.6 ms -> buys 1 profitable switch (2.5 ms).
        conf_mask3 = np.array([True, True, True, False])
        oracle3, z3 = oracle_under_cost_budget(dev, costs_ms, conf_mask3)
        self.assertTrue(oracle3["oracle_feasible"])
        self.assertEqual(oracle3["dev_acquisitions"], 1)
        self.assertAlmostEqual(oracle3["oracle_accuracy_gain_vs_g0_pp"], 25.0)

    def test_online_reads_and_profile_probes(self):
        cfg = dict(image_size=16, normalize_mean=[0] * 3, normalize_std=[1] * 3,
                   local_contrast_window=3, ridge_alpha=1.0, profile_tracks=2, online_warmup=1)
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            Image.new("RGB", (16, 16), (10, 0, 0)).save(path / "a.png")
            Image.new("RGB", (16, 16), (0, 255, 0)).save(path / "b.png")
            online = Online(path, model, torch.device("cpu"), cfg)

            # Test frame15 only reads frame15 and skips quality.
            paths15 = TrackPaths("a", "must-never-open.png", "b.png", 4.0, "clean_clean")
            with patch("voi.benchmark.quality", wraps=quality) as feat15, patch.object(
                    online, "read", wraps=online.read) as read15:
                r15 = online.track(paths15, ("clean", "clean"), Rule("frame15", family="fixed"), None)
            self.assertEqual((feat15.call_count, read15.call_count, r15["n_read15"], r15["prediction"]),
                             (0, 1, 1, 1))

            # Test g0_roi skips quality() and uses g1_roi.
            paths = TrackPaths("a", "a.png", "b.png", 4.0, "clean_clean")
            routers = Routers(
                g0=Constant(0.0), g1=Constant(1.0), g1_roi=Constant(1.0),
                mlp_u=Constant(0.0), gate=Constant(1.0), defer_cost=0.5, lam=0.001, alpha=1.0
            )
            with patch("voi.benchmark.quality", wraps=quality) as feat_roi, patch.object(
                    online, "read", wraps=online.read) as read_roi:
                r_roi = online.track(paths, ("clean", "clean"), Rule("g0_roi", family="defer1"), routers)
            self.assertEqual((feat_roi.call_count, read_roi.call_count, r_roi["n_quality"], r_roi["n_read15"]),
                             (0, 2, 0, 1))

            # Test gate acquires and defers strictly according to decisions.
            for buy in (False, True):
                for defer in (False, True):
                    p_obj = TrackPaths("a", "a.png", "b.png" if defer else "must-never-open.png", 4.0, "clean_clean")
                    m = Constant(float(defer))
                    r_obj = Routers(m, m, m, m, Constant(float(buy)), 0.5, 0.001, 1.0)
                    with patch("voi.benchmark.quality", wraps=quality) as feat, patch.object(
                            online, "read", wraps=online.read) as read:
                        res = online.track(p_obj, ("clean", "clean"), Rule("gate", family="acquire2", cutoff=0.5), r_obj)
                    self.assertEqual((feat.call_count, read.call_count, res["n_read15"], res["n_quality"], res["prediction"]),
                                     (int(buy), 1 + int(defer), int(defer), int(buy), int(defer)))

            # Test profile() returns non-negative gate, quality, defer costs.
            sample = pd.DataFrame([
                {"track_id": "a", "frame0": "a.png", "frame15": "b.png", "log_roi_area": 4.0},
                {"track_id": "b", "frame0": "a.png", "frame15": "b.png", "log_roi_area": 4.0},
            ])
            prof_log, costs = profile(online, sample, cfg, seed=17)
            self.assertEqual(set(costs.keys()), {"gate", "quality", "defer"})
            self.assertEqual(len(prof_log), 10)

    def test_paired_holm_and_id_pooled_reporting(self):
        mean, _, _, p_val, sensitive = paired([0, 0, 1], np.random.default_rng(17), 200)
        self.assertAlmostEqual(mean, 1 / 3)
        self.assertTrue(sensitive)
        self.assertGreaterEqual(p_val, 0.0)
        self.assertLessEqual(p_val, 1.0)

        adj = holm_bonferroni([0.01, 0.04, np.nan, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[3], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertTrue(np.isnan(adj[2]))

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            rows = []
            for cond in ("clean_clean", "blur_clean"):
                for tid, cls in [("t1", 0), ("t2", 1)]:
                    for pol in ("gate", "window", "confidence", "always_acquire", "gate_rq2"):
                        correct = (pol in ("gate", "gate_rq2")) or (tid == "t1")
                        rows.append({
                            "seed": 17, "condition": cond, "track_id": tid, "class_id": cls,
                            "policy": pol, "policy_family": "acquire2",
                            "max_prob": 0.6, "norm_entropy": 0.4, "g0": 0.1, "g1": 0.2,
                            "d0": False, "d1": pol in ("gate", "gate_rq2", "always_acquire"),
                            "v": 0.2 if tid == "t2" else -0.1,
                            "changed": pol in ("gate", "gate_rq2", "always_acquire"),
                            "added_defer": pol in ("gate", "gate_rq2", "always_acquire"),
                            "cancelled_defer": False,
                            "fixed_error": (pol in ("gate", "gate_rq2")) and (tid == "t2"),
                            "introduced_error": False,
                            "g0_correct": tid == "t1",
                            "correct": correct,
                            "replay_prediction": cls if correct else 1 - cls,
                            "prediction": cls if correct else 1 - cls,
                            "acquire": pol in ("gate", "window", "always_acquire", "gate_rq2"),
                            "defer": pol in ("gate", "gate_rq2", "always_acquire"),
                            "n_quality": int(pol in ("gate", "window", "always_acquire", "gate_rq2")),
                            "n_read15": int(pol in ("gate", "gate_rq2", "always_acquire")),
                            "latency_ms": 1.0 if pol != "always_acquire" else 1.5,
                            "utility": float(correct) - 0.001,
                            "peak_vram_mb": 0.0,
                        })
            cfg = {"bootstrap_samples": 100}
            proto = {"seeds": {"17": {
                "costs_ms": {"gate": 0.05, "quality": 0.1, "defer": 0.4},
                "latency_cal": {"latency_tolerance_ms": 0.5},
                "train_stats": {"peak_vram_mb": 0.0},
            }}}
            reports(out, pd.DataFrame(rows), cfg, "ok", protocol=proto, gpu_hours=0.01)
            rq1 = pd.read_csv(out / "rq1.csv")
            rq2 = pd.read_csv(out / "rq2.csv")
            self.assertIn("id_pooled", set(rq1.condition))
            self.assertIn("macro_f1", rq1.columns)
            self.assertIn("p_holm", rq1.columns)
            self.assertIn("approx_savings_vs_always_acquire_ms", rq2.columns)
            self.assertTrue((out / "summary.md").is_file())
            self.assertTrue((out / "accuracy_latency.png").is_file())

    def test_end_to_end_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            out = Path(d) / "out"
            _write_synthetic_gtsrb(root, classes=(0, 1), tracks_per_class=8, size=16)
            cfg = {
                "seeds": [17],
                "split_seed": 17,
                "dev_fit_fraction": 0.15,
                "dev_cal_fraction": 0.15,
                "eval_fraction": 0.20,
                "train_val_fraction": 0.25,
                "image_size": 16,
                "crop": "full_frame",
                "normalize_mean": [0.485, 0.456, 0.406],
                "normalize_std": [0.229, 0.224, 0.225],
                "fusion": "mean_logits",
                "fusion_modes": ["mean", "max_conf", "conf_weighted", "entropy_weighted"],
                "primary_fusion": "entropy_weighted",
                "tau_grid": [0.5, 1.0, 2.0, 4.0],
                "tau_tune_scope": "always_both",
                "early_stop_oracle": False,
                "include_legacy_policies": False,
                "corruption_version": "pil-v2",
                "gaussian_radius": 1.6,
                "motion_width": 5,
                "epochs": 1,
                "early_stopping_patience": 1,
                "batch_size": 4,
                "learning_rate": 0.0003,
                "weight_decay": 0.0001,
                "amp": False,
                "imagenet": False,
                "folds": 2,
                "ridge_alpha": 1.0,
                "alpha_grid": [1.0],
                "cost_per_ms": 0.001,
                "lambda_grid": [0.001],
                "acquire_budget": 0.10,
                "defer_budget": 0.10,
                "sensitivity_budgets": [0.05, 0.10, 0.15, 0.25],
                "local_contrast_window": 3,
                "bootstrap_samples": 20,
                "profile_tracks": 2,
                "cal_timing_repeats": 2,
                "online_warmup": 1,
                "hours": 1,
                "report_reserve_hours": 0.1,
                "optional_throughput": False,
            }
            cfg_path = Path(d) / "smoke.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            run(data=root, out=out, config=cfg_path, device="cpu")
            for fname in (
                "manifest.csv", "protocol.json", "provenance.json", "cost_profile.csv",
                "track_results.parquet", "fusion_ablation.csv", "rq2.csv",
                "rq2_sensitivity.csv", "accuracy_latency.png", "pareto_fusion.png", "summary.md",
            ):
                self.assertTrue((out / fname).is_file(), f"Missing output: {fname}")
            proto = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
            self.assertIn("17", proto["seeds"])
            self.assertIn("latency_cal", proto["seeds"]["17"])
            self.assertIn("locked_taus", proto["seeds"]["17"])
            self.assertIn("tau_tuning", proto["seeds"]["17"])

            # Verify ID + symmetric OOD conditions, frame15 single-frame cost, CPU gpu_hours == 0, and resume idempotency.
            tracks = pd.read_parquet(out / "track_results.parquet")
            self.assertTrue(
                {"clean_clean", "blur_clean", "clean_blur", "blur_blur", "motion_clean", "clean_motion"}
                .issubset(set(tracks.condition))
            )
            f15 = tracks[tracks.policy.eq("frame15")]
            self.assertTrue(np.allclose(f15["cost_ms_est"].to_numpy(), 0.0))
            rq2 = pd.read_csv(out / "rq2.csv")
            self.assertTrue({"id_pooled", "ood_pooled"}.issubset(set(rq2.condition)))
            self.assertTrue(np.allclose(rq2["gpu_hours"].to_numpy(), 0.0))
            run(data=root, out=out, config=cfg_path, device="cpu")
            self.assertTrue((out / "cache/17/latency_cal.json").is_file())

    def test_select_hyperparams_respects_latency_budget(self):
        rng = np.random.default_rng(11)
        rows = []
        for idx in range(20):
            rows.append({
                "track_id": f"t_{idx:03d}",
                "condition": "clean_clean",
                "class_id": 1,
                "p0": 0,
                "p15": 1,
                "pf": 1,
                "max_prob": float(0.5 + 0.02 * idx),
                "margin": float(rng.uniform(0.1, 0.4)),
                "norm_entropy": float(rng.uniform(0.2, 0.7)),
                "log_roi_area": float(rng.uniform(4.0, 6.0)),
                "laplacian_var": float(rng.uniform(0.01, 0.05)),
                "local_contrast": float(rng.uniform(0.05, 0.2)),
                "gain": 1 if idx < 18 else 0,
            })
        df = pd.DataFrame(rows)
        dev_fit = df.iloc[:10].reset_index(drop=True)
        dev_cal = df.iloc[10:].reset_index(drop=True)
        cfg = {
            "folds": 2,
            "ridge_alpha": 1.0,
            "alpha_grid": [1.0],
            "cost_per_ms": 0.001,
            "lambda_grid": [0.001, 0.50],
            "acquire_budget": 0.10,
            "defer_budget": 0.10,
        }
        costs_ms = {"gate": 0.01, "quality": 0.02, "defer": 2.0}
        routers, records = select_hyperparams(dev_fit, dev_cal, cfg, seed=17, costs_ms=costs_ms)
        self.assertEqual(routers.lam, 0.50)
        by_lam = {r["lam"]: r for r in records}
        self.assertFalse(by_lam[0.001]["feasible"])
        self.assertTrue(by_lam[0.50]["feasible"])

    def test_oracle_net_gain_subtracts_quality_cost(self):
        dev = pd.DataFrame(dict(
            track_id=list("abcd"),
            condition=["clean_clean"] * 4,
            max_prob=[0.5] * 4,
            gate=[2.0, 1.0, 0.0, 0.0],
            v=[1.0, 0.4, -1.0, 0.0],
            gain=[1, 1, 1, 1],
            p0=[0, 0, 0, 0],
            pf=[1, 1, 1, 1],
            class_id=[1, 1, 1, 1],
            d0=[False, False, False, False],
            d1=[True, False, False, False],
        ))
        costs_ms = {"gate": 0.0, "quality": 2.0, "defer": 1.0}
        # Budget = 3 defers (3.0 ms); row a costs 3.0 ms and has v = 1.0, q_util_cost = 0.25 * 2.0 = 0.5.
        conf_mask = np.array([True, True, True, False])
        oracle, z = oracle_under_cost_budget(dev, costs_ms, conf_mask, lam=0.25)
        self.assertEqual(int(z.sum()), 1)
        self.assertAlmostEqual(oracle["oracle_net_gain"], (1.0 - 0.5) / 4.0)

    def test_ci_verdict_covers_all_regimes(self):
        self.assertIn("≥ +1", _ci_verdict(1.2, 2.5))
        v_ambig_rej = _ci_verdict(-0.5, 0.8)
        self.assertIn("loại mục tiêu +1", v_ambig_rej)
        self.assertIn("CI chứa 0", v_ambig_rej)
        self.assertIn("thấp hơn", _ci_verdict(-1.5, -0.2))
        self.assertIn("dương nhưng loại mục tiêu", _ci_verdict(0.2, 0.8))
        self.assertIn("chưa loại +1", _ci_verdict(-0.2, 1.5))
        self.assertIn("chưa đạt biên +1", _ci_verdict(0.3, 1.5))

    def test_fast_predictors_match_sklearn(self):
        rng = np.random.default_rng(42)
        n = 40
        x = rng.normal(size=(n, 3))
        x[:, 1] = 2.5  # constant/zero-variance column
        q = rng.normal(size=(n, 3))
        xq = np.hstack((x, q))
        y = 0.7 * x[:, 0] - 0.3 * q[:, 1] + 0.4 * x[:, 0] * q[:, 2] + 0.2 * (x[:, 0] ** 2)

        x_test = rng.normal(size=(12, 3))
        x_test[:, 1] = 2.5
        xq_test = np.hstack((x_test, rng.normal(size=(12, 3))))

        for builder, transform, inp_tr, inp_te in [
            (ridge(1.0), None, x, x_test),
            (ridge_gate(1.0), _poly2_features, x, x_test),
            (ridge_interact(1.0), _interact_xq_features, xq, xq_test),
        ]:
            fast = builder.fit(inp_tr, y)
            tr_feat = transform(inp_tr) if transform is not None else inp_tr
            te_feat = transform(inp_te) if transform is not None else inp_te
            sk = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(tr_feat, y)
            pred_fast = fast.predict(inp_te)
            pred_sk = sk.predict(te_feat)
            self.assertTrue(np.allclose(pred_fast, pred_sk, atol=1e-10, rtol=1e-10))
            for i in range(len(inp_te)):
                single_pred = fast.predict(inp_te[i:i + 1])
                self.assertEqual(float(single_pred[0]), float(pred_fast[i]))

        fast_mlp = _fit_mlp_u(x, y, seed=17)
        sk_mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", alpha=1e-2, max_iter=2000, random_state=17),
        ).fit(x, y)
        pred_fast_mlp = fast_mlp.predict(x_test)
        pred_sk_mlp = sk_mlp.predict(x_test)
        self.assertTrue(np.allclose(pred_fast_mlp, pred_sk_mlp, atol=1e-10, rtol=1e-10))
        for i in range(len(x_test)):
            single_pred = fast_mlp.predict(x_test[i:i + 1])
            self.assertEqual(float(single_pred[0]), float(pred_fast_mlp[i]))

    def test_gate_poly2_captures_nonmonotonic_voi(self):
        rng = np.random.default_rng(19)
        p = rng.uniform(0.0, 1.0, size=200)
        x = np.column_stack((p, rng.uniform(0.0, 0.5, size=200), 1.0 - p))
        v = 0.7 - 4.0 * (p - 0.5) ** 2

        lin = ridge(1.0).fit(x, v)
        poly = ridge_gate(1.0).fit(x, v)
        mse_lin = float(np.mean((lin.predict(x) - v) ** 2))
        mse_poly = float(np.mean((poly.predict(x) - v) ** 2))
        self.assertLess(mse_poly, mse_lin * 0.1)

    def test_select_hyperparams_fits_mlp_once_without_warnings(self):
        rng = np.random.default_rng(23)
        rows = []
        for idx in range(24):
            rows.append({
                "track_id": f"t_{idx:03d}",
                "condition": "clean_clean",
                "class_id": idx % 2,
                "p0": 0,
                "p15": idx % 2,
                "pf": idx % 2,
                "max_prob": float(rng.uniform(0.3, 0.95)),
                "margin": float(rng.uniform(0.05, 0.6)),
                "norm_entropy": float(rng.uniform(0.1, 0.9)),
                "log_roi_area": float(rng.uniform(4.0, 8.0)),
                "laplacian_var": float(rng.uniform(0.001, 0.05)),
                "local_contrast": float(rng.uniform(0.02, 0.2)),
                "gain": int(idx % 3 == 0),
            })
        df = pd.DataFrame(rows)
        dev_fit = df.iloc[:14].reset_index(drop=True)
        dev_cal = df.iloc[14:].reset_index(drop=True)
        cfg = {
            "folds": 3,
            "ridge_alpha": 1.0,
            "alpha_grid": [0.1, 1.0],
            "cost_per_ms": 0.001,
            "lambda_grid": [0.001, 0.01],
            "acquire_budget": 0.20,
            "defer_budget": 0.20,
        }
        costs_ms = {"gate": 0.005, "quality": 0.05, "defer": 1.0}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch("voi.routers._fit_mlp_u", wraps=_fit_mlp_u) as mock_mlp:
                _, records = select_hyperparams(dev_fit, dev_cal, cfg, seed=17, costs_ms=costs_ms)
        self.assertEqual(len(records), 4)
        self.assertEqual(mock_mlp.call_count, 1)
        conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        self.assertEqual(len(conv_warnings), 0)

    def test_train_augment_flag_and_recipe(self):
        cfg = {
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "train_augment": True,
        }
        aug = train_transform(cfg)
        types = [type(t) for t in aug.transforms]
        self.assertIn(RandomAffine, types)
        self.assertIn(ColorJitter, types)
        self.assertNotIn(RandomHorizontalFlip, types)
        out = aug(Image.new("RGB", (32, 32), (120, 80, 40)))
        self.assertEqual(tuple(out.shape), (3, 32, 32))

    def test_fuse_logits_modes_and_asymmetric_behavior(self):
        # Asymmetric pair: frame0 is blurry/flat favoring wrong class 1; frame15 is sharp favoring class 0.
        z0 = torch.tensor([[1.0, 2.2, 1.0, 1.0]], dtype=torch.float32)
        z15 = torch.tensor([[6.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

        self.assertEqual(int(fuse_logits(z0, z15, mode="mean").argmax(dim=-1).item()), 0)
        # Stronger wrong-class peak in blurry frame0 pulls mean fusion off when z15 is moderately confident.
        z0_pull = torch.tensor([[0.0, 4.0, 3.8, 3.8]], dtype=torch.float32)
        z15_sharp = torch.tensor([[3.8, 0.0, 0.0, 0.0]], dtype=torch.float32)
        self.assertEqual(int(fuse_logits(z0_pull, z15_sharp, mode="mean").argmax(dim=-1).item()), 1)
        for mode in ("max_conf", "conf_weighted", "entropy_weighted"):
            fused_t = fuse_logits(z0_pull, z15_sharp, mode=mode, tau=2.0)
            fused_np = fuse_logits_np(z0_pull.numpy(), z15_sharp.numpy(), mode=mode, tau=2.0)
            self.assertEqual(int(fused_t.argmax(dim=-1).item()), 0)
            self.assertTrue(np.allclose(fused_t.numpy(), fused_np, atol=1e-7))

        with self.assertRaises(ValueError):
            fuse_logits(z0, z15, mode="unknown_mode")

    def test_tune_fusion_tau_no_eval_leakage(self):
        rng = np.random.default_rng(31)
        rows = []
        for idx, split in enumerate(["dev_cal"] * 6 + ["eval"] * 6):
            rows.append({"track_id": f"t_{idx:02d}", "class_id": idx % 4, "split": split})
        table = pd.DataFrame(rows)

        n = len(table)
        l0_clean = rng.normal(scale=0.5, size=(n, 4)).astype(np.float32)
        l15_clean = rng.normal(scale=0.5, size=(n, 4)).astype(np.float32)
        for i, cls in enumerate(table.class_id):
            l15_clean[i, cls] += 3.0
        l0_blur = rng.normal(scale=0.3, size=(n, 4)).astype(np.float32)
        l15_blur = rng.normal(scale=0.3, size=(n, 4)).astype(np.float32)
        q_dummy = np.zeros((n, 3), dtype=np.float64)

        cache_a = {
            (0, "clean"): (l0_clean.copy(), q_dummy),
            (15, "clean"): (l15_clean.copy(), q_dummy),
            (0, "gaussian"): (l0_blur.copy(), q_dummy),
            (15, "gaussian"): (l15_blur.copy(), q_dummy),
        }
        taus_a, recs_a = tune_fusion_tau(table, cache_a, CONDITIONS, [0.5, 2.0, 8.0], defer_budget=0.25)

        # Mutate eval slice aggressively and confirm locked taus and tuning records are identical.
        cache_b = {k: (v[0].copy(), v[1]) for k, v in cache_a.items()}
        eval_mask = table.split.eq("eval").to_numpy()
        for k in cache_b:
            cache_b[k][0][eval_mask] = -100.0
        taus_b, recs_b = tune_fusion_tau(table, cache_b, CONDITIONS, [0.5, 2.0, 8.0], defer_budget=0.25)

        self.assertEqual(taus_a, taus_b)
        self.assertEqual(recs_a, recs_b)
        self.assertIn(taus_a["entropy_weighted"], [0.5, 2.0, 8.0])
        self.assertIn(taus_a["conf_weighted"], [0.5, 2.0, 8.0])

    def test_margin_and_budget_matched_zero_cost_rules(self):
        df = pd.DataFrame({
            "track_id": ["t0", "t1", "t2", "t3"],
            "condition": ["blur_clean"] * 4,
            "class_id": [0, 1, 2, 3],
            "p0": [0, 0, 2, 0],
            "p15": [0, 1, 2, 3],
            "pf_entropy_weighted": [0, 1, 2, 3],
            "max_prob": [0.8, 0.6, 0.5, 0.4],
            "margin": [0.6, 0.1, 0.3, 0.05],
            "norm_entropy": [0.2, 0.5, 0.4, 0.8],
            "log_roi_area": [4.0, 5.0, 4.5, 6.0],
            "g0_entropy_weighted": [0.1, 0.9, 0.3, 0.8],
            "g1_roi_entropy_weighted": [0.2, 0.95, 0.1, 0.85],
        })
        ids = df.track_id.to_numpy()
        r_margin = budget_rule("margin__ew", -df.margin.to_numpy(), ids, 2, family="defer1",
                               router="margin", fusion_mode="entropy_weighted", fusion_tau=2.0)
        r_g0 = budget_rule("ridge_basic__ew", df.g0_entropy_weighted.to_numpy(), ids, 2, family="defer1",
                           router="ridge_basic", fusion_mode="entropy_weighted", fusion_tau=2.0, use_budget_cutoff=True)
        r_roi = budget_rule("g0_roi__ew", df.g1_roi_entropy_weighted.to_numpy(), ids, 2, family="defer1",
                            router="g0_roi", fusion_mode="entropy_weighted", fusion_tau=2.0, use_budget_cutoff=True)

        routers = Routers(
            g0=Constant(0.0), g1=None, g1_roi=Constant(0.0), mlp_u=Constant(0.0),
            gate=None, defer_cost=0.5, lam=0.001, alpha=1.0,
        )
        # Override g0/g1_roi predictors to match row values during single-track Rule.defer calls.
        class Lookup:
            def __init__(self, values):
                self.values = list(values)
                self.idx = 0

            def predict(self, _x):
                v = self.values[self.idx]
                self.idx += 1
                return np.array([v], dtype=float)

        for rule, col in [(r_margin, None), (r_g0, "g0_entropy_weighted"), (r_roi, "g1_roi_entropy_weighted")]:
            buy_off, def_off, _ = offline_outcomes(rule, df, routers)
            self.assertFalse(buy_off.any())
            self.assertEqual(int(def_off.sum()), 2)
            r_sim = Routers(
                g0=Lookup(df.g0_entropy_weighted) if col == "g0_entropy_weighted" else Constant(0.0),
                g1=None,
                g1_roi=Lookup(df.g1_roi_entropy_weighted) if col == "g1_roi_entropy_weighted" else Constant(0.0),
                mlp_u=Constant(0.0), gate=None, defer_cost=0.5, lam=0.001, alpha=1.0,
            )
            for idx, row in enumerate(df.itertuples()):
                x = np.array([[row.max_prob, row.margin, row.norm_entropy]], dtype=np.float64)
                self.assertFalse(rule.buy(x, row.track_id, r_sim, row.condition))
                self.assertEqual(rule.defer(x, None, row.log_roi_area, row.track_id, r_sim, False, row.condition),
                                 bool(def_off[idx]))

    def test_online_track_fusion_modes_parity(self):
        cfg = dict(image_size=16, normalize_mean=[0] * 3, normalize_std=[1] * 3,
                   local_contrast_window=3, ridge_alpha=1.0, profile_tracks=2, online_warmup=1)
        # Output 4 logits using a fixed linear projection over pooled RGB channels.
        conv = torch.nn.Conv2d(3, 4, kernel_size=1, bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[0, 0, 0, 0] = 1.0
            conv.weight[1, 1, 0, 0] = 1.0
            conv.weight[2, 2, 0, 0] = 1.0
            conv.weight[3, 0, 0, 0] = 0.5
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), conv, torch.nn.Flatten()).eval()

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            Image.new("RGB", (16, 16), (60, 80, 70)).save(path / "f0.png")
            Image.new("RGB", (16, 16), (255, 0, 0)).save(path / "f15.png")
            online = Online(path, model, torch.device("cpu"), cfg)

            with torch.inference_mode():
                z0 = online.infer([online.read("f0.png", "clean")])[0]
                z15 = online.infer([online.read("f15.png", "clean")])[0]

            # Never reads frame15 when frame0 does not defer.
            p_no_defer = TrackPaths("a", "f0.png", "must-not-read.png", 4.0, "clean_clean")
            with patch.object(online, "read", wraps=online.read) as read_spy:
                res0 = online.track(p_no_defer, ("clean", "clean"), Rule("frame0", family="fixed", router="frame0"), None)
            self.assertEqual((read_spy.call_count, res0["n_read15"], res0["prediction"]), (1, 0, int(z0.argmax())))

            p_defer = TrackPaths("a", "f0.png", "f15.png", 4.0, "clean_clean")
            for mode in FUSION_MODES:
                rule = Rule(f"always_both__{mode}", family="fixed", router="always_both",
                            fusion_mode=mode, fusion_tau=2.0)
                res = online.track(p_defer, ("clean", "clean"), rule, None)
                expected = int(fuse_logits_np(z0, z15, mode=mode, tau=2.0).argmax())
                self.assertEqual(res["prediction"], expected)
                self.assertEqual(res["n_read15"], 1)
                self.assertEqual(res["n_quality"], 0)

    def test_fixed_budget_topk_exact_and_invariants(self):
        self.assertEqual(budget_k(261, 0.10), 26)
        self.assertEqual(budget_k(10, 0.0), 0)
        self.assertEqual(budget_k(10, 1.0), 10)

        # Tied scores must break deterministically by track_id hash regardless of input row order.
        scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9], dtype=float)
        ids = np.array(["trk_a", "trk_b", "trk_c", "trk_d", "trk_e"])
        m1 = select_topk_mask(scores, ids, 3)
        perm = np.array([3, 1, 4, 0, 2])
        m2 = select_topk_mask(scores[perm], ids[perm], 3)
        self.assertEqual(int(m1.sum()), 3)
        self.assertTrue(bool(m1[4]))
        self.assertEqual(set(ids[m1]), set(ids[perm][m2]))

        rng = np.random.default_rng(7)
        rows = []
        for seed in (17, 29):
            for cond in ("clean_clean", "blur_clean"):
                for i in range(25):
                    y = i % 3
                    p0 = y if i < 16 else (y + 1) % 3
                    pf = y if i >= 12 else (y + 1) % 3
                    rows.append({
                        "seed": seed,
                        "condition": cond,
                        "track_id": f"00000_{i:05d}",
                        "class_id": y,
                        "p0": p0,
                        "p15": pf,
                        "pf_mean": pf,
                        "max_prob": 0.4 if i % 4 == 0 else float(rng.uniform(0.3, 0.95)),
                        "margin": 0.1 if i % 4 == 0 else float(rng.uniform(0.05, 0.6)),
                        "g0_mean": float(rng.normal(scale=0.3)),
                    })
        eval_df = pd.DataFrame(rows)
        inv = verify_fixed_budget_invariants(eval_df, budget=0.10, fusion_mode="mean")
        self.assertTrue(inv["all_passed"])
        self.assertEqual(inv["blocks_checked"], 4)
        self.assertEqual(inv["k_values"], [2])

        fixed_df = evaluate_fixed_budget(eval_df, budgets=(0.10,), fusion_mode="mean")
        self.assertEqual(len(fixed_df), 4 * 5)
        for (_, _), grp in fixed_df.groupby(["seed", "condition"]):
            by_r = grp.set_index("router")
            self.assertGreaterEqual(by_r.loc["oracle", "accuracy"], by_r.loc["ridge_basic", "accuracy"])
            self.assertGreaterEqual(by_r.loc["oracle", "accuracy"], by_r.loc["margin", "accuracy"])
            self.assertGreaterEqual(by_r.loc["oracle", "accuracy"], by_r.loc["confidence", "accuracy"])

    def test_select_zero_cost_routers_separate_alpha_g0(self):
        # Construct dev_fit + multi-condition dev_cal where g0 strictly prefers alpha=1000.0
        # while g1_roi prefers alpha=0.01, proving g0 no longer follows g1_roi's alpha.
        rng = np.random.default_rng(7)
        n_fit = 60
        z = rng.normal(size=n_fit)
        w = rng.normal(size=n_fit)
        dev_fit = pd.DataFrame({
            "track_id": [f"f_{i:03d}" for i in range(n_fit)],
            "condition": ["clean_clean"] * n_fit,
            "class_id": np.ones(n_fit, dtype=int),
            "p0": np.zeros(n_fit, dtype=int),
            "pf_mean": np.ones(n_fit, dtype=int),
            "gain_mean": 0.2 * z + w,
            "max_prob": z + 0.05 * w,
            "margin": z,
            "norm_entropy": rng.normal(scale=0.01, size=n_fit),
            "log_roi_area": -w + 0.5 * z,
        })

        cal_rows = []
        for cond in ("clean_clean", "blur_clean"):
            for i in range(30):
                pos = i < 3
                cal_rows.append({
                    "track_id": f"c_{i:03d}",
                    "condition": cond,
                    "class_id": 1,
                    "p0": 0 if pos else 1,
                    "pf_mean": 1 if pos else 0,
                    "gain_mean": 1 if pos else -1,
                    "max_prob": (2.0 if pos else -2.0) + 0.05 * (-2.0 if pos else 2.0),
                    "margin": 2.0 if pos else -2.0,
                    "norm_entropy": 0.0,
                    "log_roi_area": 2.0 if pos else -2.0,
                })
        dev_cal = pd.DataFrame(cal_rows)
        cfg = {
            "ridge_alpha": 1.0,
            "alpha_grid": [0.01, 1000.0],
            "cost_per_ms": 0.001,
            "defer_budget": 0.10,
        }
        routers, records = select_zero_cost_routers(
            dev_fit, dev_cal, cfg, seed=17, costs_ms={"gate": 0.0, "quality": 0.0, "defer": 1.0}, fusion_mode="mean"
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(routers.alpha_g0, 1000.0)
        self.assertEqual(routers.alpha_g1_roi, 0.01)
        self.assertEqual(routers.alpha, 1000.0)
        self.assertEqual(routers.seed, 17)
        self.assertEqual(routers.fusion_mode, "mean")
        self.assertTrue(all(r["selection_rule"] == "per_condition_topk" for r in records))

    def test_paired_fixed_budget_bootstrap_and_paper_outputs(self):
        rng = np.random.default_rng(123)
        eval_rows = []
        online_rows = []
        for seed in (17, 29, 42):
            for cond in ("clean_clean", "blur_clean", "motion_clean"):
                for i in range(20):
                    tid = f"00000_{i:05d}"
                    y = i % 3
                    p0 = y if i < 12 else (y + 1) % 3
                    pf = y if i < 16 else (y + 2) % 3
                    m_score = float(0.05 if i >= 12 else 0.7)
                    c_score = float(0.8 if i >= 12 else 0.5)
                    r_score = float(0.9 if i in (12, 13, 14) else -0.5)
                    eval_rows.append({
                        "seed": seed,
                        "condition": cond,
                        "track_id": tid,
                        "class_id": y,
                        "p0": p0,
                        "p15": pf,
                        "pf_mean": pf,
                        "max_prob": c_score,
                        "margin": m_score,
                        "g0_mean": r_score,
                    })
                    if cond in ("clean_clean", "blur_clean"):
                        for pol, rtr, defer_flag in [
                            ("frame0", "frame0", False),
                            ("frame15", "frame15", True),
                            ("always_both__mean", "always_both", True),
                            ("confidence__mean", "confidence", i in (12, 13)),
                            ("margin__mean", "margin", i in (12, 13)),
                            ("ridge_basic__mean", "ridge_basic", i in (12, 13)),
                        ]:
                            correct = (pf == y) if defer_flag else (p0 == y)
                            online_rows.append({
                                "seed": seed,
                                "condition": cond,
                                "track_id": tid,
                                "policy": pol,
                                "router": rtr,
                                "correct": bool(correct),
                                "defer": bool(defer_flag),
                                "n_read15": int(defer_flag),
                                "latency_ms": float(0.4 + 0.3 * int(defer_flag) + rng.uniform(0.0, 0.05)),
                                "latency_source": "remeasured_online",
                            })

        eval_df = pd.DataFrame(eval_rows)
        fixed_df = evaluate_fixed_budget(eval_df, budgets=(0.10,), fusion_mode="mean")
        t1 = build_table1_fixed_budget(fixed_df, budget=0.10)
        self.assertEqual(len(t1), 5)
        self.assertEqual(
            t1["Router"].tolist(),
            ["Random (kỳ vọng)", "Confidence", "Margin", "Ridge", "Oracle (cận trên)"],
        )
        self.assertIn("±", t1.iloc[0]["ID"])
        self.assertIn("±", t1.iloc[0]["OOD"])

        t2, t2_seed = build_table2_online_cost(pd.DataFrame(online_rows))
        self.assertEqual(len(t2), 6)
        self.assertEqual(len(t2_seed), 18)
        f15_row = t2[t2["policy_key"] == "frame15"].iloc[0]
        self.assertAlmostEqual(f15_row["% trả ở F0"], 0.0)
        self.assertAlmostEqual(f15_row["Số lượt CNN/biển"], 1.0)
        f0_row = t2[t2["policy_key"] == "frame0"].iloc[0]
        self.assertAlmostEqual(f0_row["% trả ở F0"], 100.0)
        self.assertAlmostEqual(f0_row["Số lượt CNN/biển"], 1.0)
        ab_row = t2[t2["policy_key"] == "always_both__mean"].iloc[0]
        self.assertAlmostEqual(ab_row["% trả ở F0"], 0.0)
        self.assertAlmostEqual(ab_row["Số lượt CNN/biển"], 2.0)

        fig1_df, detail_df = paired_fixed_budget_bootstrap(
            eval_df,
            budget=0.10,
            fusion_mode="mean",
            n_bootstrap=80,
            bootstrap_seed=17,
        )
        self.assertEqual(len(fig1_df), 4)
        self.assertFalse(detail_df.empty)
        self.assertTrue((fig1_df["ci_low_pp"] <= fig1_df["diff_pp"]).all())
        self.assertTrue((fig1_df["diff_pp"] <= fig1_df["ci_high_pp"]).all())

        # Boundary k=0 and k=N bootstrap diffs must collapse to zero.
        fig0, _ = paired_fixed_budget_bootstrap(eval_df, budget=0.0, fusion_mode="mean", n_bootstrap=20)
        self.assertTrue(np.allclose(fig0["diff_pp"], 0.0))
        self.assertTrue(np.allclose(fig0["ci_low_pp"], 0.0))
        self.assertTrue(np.allclose(fig0["ci_high_pp"], 0.0))

        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            png_path = plot_figure1_paired_diff(fig1_df, out_dir / "figure1_paired_diff.png")
            self.assertTrue(Path(png_path).is_file())
            self.assertGreater(Path(png_path).stat().st_size, 1000)
            md_path = write_paper_summary(
                out_dir,
                t1,
                t2,
                fig1_df,
                meta={
                    "run_mode": "full",
                    "eval_role": "exploratory",
                    "seeds": [17, 29, 42],
                    "bootstrap_samples": 80,
                    "baseline_git_sha": "e357f23906ac1623b1a6ab7634814ee2534a0747",
                    "benchmark_git_sha": "testsha",
                },
            )
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Bảng 1", md_text)
            self.assertIn("Bảng 2", md_text)
            self.assertIn("Hình 1", md_text)

    def test_benchmark_pipeline_cache_recovery_selective_remeasure_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            old_out = Path(d) / "old_run"
            new_out = Path(d) / "new_benchmark"
            _write_synthetic_gtsrb(root, classes=(0, 1), tracks_per_class=8, size=16)

            base_cfg = {
                "seeds": [17],
                "split_seed": 17,
                "dev_fit_fraction": 0.15,
                "dev_cal_fraction": 0.15,
                "eval_fraction": 0.20,
                "train_val_fraction": 0.25,
                "image_size": 16,
                "crop": "full_frame",
                "normalize_mean": [0.485, 0.456, 0.406],
                "normalize_std": [0.229, 0.224, 0.225],
                "fusion": "mean_logits",
                "fusion_modes": ["mean", "entropy_weighted"],
                "primary_fusion": "mean",
                "tau_grid": [1.0, 2.0],
                "tau_tune_scope": "always_both",
                "early_stop_oracle": False,
                "include_legacy_policies": False,
                "corruption_version": "pil-v2",
                "gaussian_radius": 1.6,
                "motion_width": 5,
                "epochs": 1,
                "early_stopping_patience": 1,
                "batch_size": 4,
                "learning_rate": 0.0003,
                "weight_decay": 0.0001,
                "amp": False,
                "imagenet": False,
                "folds": 2,
                "ridge_alpha": 1.0,
                "alpha_grid": [0.1, 1.0],
                "cost_per_ms": 0.001,
                "lambda_grid": [0.001],
                "acquire_budget": 0.10,
                "defer_budget": 0.10,
                "sensitivity_budgets": [0.05, 0.10, 0.25],
                "local_contrast_window": 3,
                "bootstrap_samples": 20,
                "profile_tracks": 2,
                "cal_timing_repeats": 2,
                "online_warmup": 1,
                "hours": 1,
                "report_reserve_hours": 0.1,
                "optional_throughput": False,
            }
            base_cfg_path = Path(d) / "base.yaml"
            base_cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
            run(data=root, out=old_out, config=base_cfg_path, device="cpu")

            bench_cfg = make_benchmark_config("smoke_test", base_cfg_path, eval_role="exploratory")
            table = manifest(root, bench_cfg, old_out / "manifest.csv")
            split_sha = json.loads((old_out / "provenance.json").read_text(encoding="utf-8"))["manifest_sha"]
            ann = annotate_manifest_eval_role(table, eval_role="exploratory")
            self.assertEqual(set(ann["eval_role"]), {"non_eval", "exploratory"})

            # Lock protocol in exploratory mode, then enforce match in confirmatory mode.
            lock_payload = {"primary_fusion": "mean", "defer_budget": 0.10, "alpha_grid": [0.1, 1.0]}
            verify_or_write_protocol_lock(new_out, lock_payload, eval_role="exploratory")
            verify_or_write_protocol_lock(new_out, lock_payload, eval_role="confirmatory")
            with self.assertRaisesRegex(ValueError, "Protocol lock mismatch"):
                verify_or_write_protocol_lock(
                    new_out,
                    {"primary_fusion": "entropy_weighted", "defer_budget": 0.10, "alpha_grid": [0.1, 1.0]},
                    eval_role="confirmatory",
                )

            req_pairs = required_frame_mode_pairs(bench_cfg)
            rec = recover_or_build_seed_cache(
                root, table[COLUMNS], bench_cfg, 17, split_sha, torch.device("cpu"),
                new_out, old_results=old_out, required_pairs=req_pairs,
            )
            self.assertEqual(rec["recovery_mode"], "recovered_cached_logits")

            old_proto = rec["old_protocol"]
            costs_ms = old_proto["seeds"]["17"]["costs_ms"]
            fit_res = fit_and_score_seed(
                table, rec["cache"], bench_cfg, 17, costs_ms,
                dev_conditions=bench_cfg["dev_id_conditions"],
                eval_conditions=bench_cfg["eval_id_conditions"],
            )

            # Force ridge_basic alpha mismatch in old_protocol copy to test selective re-measurement.
            rec_mod = dict(rec)
            old_proto_mod = json.loads(json.dumps(old_proto))
            old_proto_mod["seeds"]["17"]["alpha_by_mode"]["mean"]["alpha_g0"] = 999.0
            rec_mod["old_protocol"] = old_proto_mod

            online_df = collect_online_table2_logs(
                root,
                {17: fit_res["eval_scores"]},
                {17: fit_res["rules"]},
                {17: fit_res["routers_primary"]},
                {17: rec_mod},
                bench_cfg,
                torch.device("cpu"),
                old_results=old_out,
                force_remeasure=False,
            )
            src_by_pol = online_df.groupby("policy")["latency_source"].unique().to_dict()
            self.assertEqual(list(src_by_pol["frame0"]), ["reused_old_log"])
            self.assertEqual(list(src_by_pol["confidence__mean"]), ["reused_old_log"])
            self.assertEqual(list(src_by_pol["ridge_basic__mean"]), ["remeasured_online"])

            # Delete old .npz cache files and verify checkpoint regeneration recovers cleanly without retraining.
            old_npz_files = sorted((old_out / "cache/17").glob("*.npz"))
            self.assertTrue(len(old_npz_files) >= 1)
            for npz_p in old_npz_files:
                npz_p.unlink()
            rec_regen = recover_or_build_seed_cache(
                root, table[COLUMNS], bench_cfg, 17, split_sha, torch.device("cpu"),
                new_out, old_results=old_out, required_pairs=req_pairs,
            )
            self.assertEqual(rec_regen["recovery_mode"], "regenerated_logits_from_checkpoint")

            # Verify 7-cell notebook JSON structure.
            nb_path = Path(__file__).resolve().parents[1] / "notebooks/run_voi_defer.ipynb"
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code_cells), 7)

    def test_proposal_inventory_exclusions_duplicates_and_roi_crop_corr(self):
        from voi.data import inventory_tracks

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            # 3 valid tracks across 2 classes with varied crop sizes and ROI sizes.
            for cls in (0, 1):
                (root / f"Train/{cls}").mkdir(parents=True, exist_ok=True)
                for trk in range(2):
                    w = 20 + 6 * trk + 4 * cls
                    h = 22 + 4 * trk + 4 * cls
                    for frame in (0, 15):
                        nm = f"Train/{cls}/{cls:05d}_{trk:05d}_{frame:05d}.png"
                        Image.new("RGB", (w, h), (30 + 50 * cls, 10 + 40 * trk, 20 + frame)).save(root / nm)
                        rows.append((cls, nm, 2, 2, w - 2, h - 2))
            # 1 missing pair (frame15 file missing on disk)
            nm_miss = "Train/0/00000_00050_00000.png"
            Image.new("RGB", (24, 24), (1, 2, 3)).save(root / nm_miss)
            rows.append((0, nm_miss, 2, 2, 20, 20))
            rows.append((0, "Train/0/00000_00050_00015.png", 2, 2, 20, 20))
            # 1 identity conflict (label=1 while filename/parent say class 0)
            for frame in (0, 15):
                nm_id = f"Train/0/00000_00051_{frame:05d}.png"
                Image.new("RGB", (24, 24), (9, 8, 7 + frame)).save(root / nm_id)
                rows.append((1, nm_id, 2, 2, 20, 20))
            # 1 invalid ROI
            for frame in (0, 15):
                nm_roi = f"Train/0/00000_00052_{frame:05d}.png"
                Image.new("RGB", (24, 24), (15, 25, 35 + frame)).save(root / nm_roi)
                rows.append((0, nm_roi, 10, 10, 8, 20))
            # 1 duplicate image content of (0, 0)
            for frame in (0, 15):
                nm_dup = f"Train/1/00001_00053_{frame:05d}.png"
                with Image.open(root / f"Train/0/00000_00000_{frame:05d}.png") as im:
                    im.save(root / nm_dup)
                rows.append((1, nm_dup, 2, 2, 16, 18))

            pd.DataFrame(rows, columns=["ClassId", "Path", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]).to_csv(
                root / "Train.csv", index=False
            )
            valid_df, excl_df, cls_df, summary = inventory_tracks(root)
            self.assertEqual(len(valid_df), 4)
            self.assertTrue({"missing_pair", "identity_conflict", "invalid_roi", "duplicate_image_content"}.issubset(
                set(excl_df["category"])
            ))
            self.assertEqual(summary["excluded_by_category"]["missing_pair"], 1)
            self.assertEqual(summary["excluded_by_category"]["duplicate_image_content"], 1)
            self.assertIsNotNone(summary["roi_crop_corr_all_valid"]["pearson_r"])
            self.assertGreater(summary["roi_crop_corr_all_valid"]["pearson_r"], 0.9)
            self.assertEqual(int(cls_df["valid_tracks"].sum()), 4)

    def test_proposal_pilot_exclusion_3fold_disjoint_and_budget_k(self):
        from voi.data import build_proposal_manifest, identify_pilot_tracks, inventory_tracks
        from voi.proposal_pipeline import create_synthetic_proposal_dataset, make_proposal_config

        self.assertEqual([budget_k(333, 0.10), budget_k(333, 0.10), budget_k(334, 0.10)], [33, 33, 33])
        cfg = make_proposal_config("full", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            synth = create_synthetic_proposal_dataset(root, n_classes=4, tracks_per_class=12, seed=17)
            valid_df, excl_df, _, _ = inventory_tracks(root, cfg)

            # Unverified pilot info must NOT fabricate 261 tracks.
            unverified = identify_pilot_tracks(root, cfg)
            self.assertFalse(unverified["verified"])
            self.assertEqual(unverified["n_pilot"], 0)

            # Manifest without expected_pilot_sha or old_results_dir must remain unverified for full mode.
            unanchored = identify_pilot_tracks(root, cfg, pilot_manifest_path=synth["pilot_manifest_path"])
            self.assertFalse(unanchored["verified"])
            self.assertEqual(unanchored["status"], "unverified_manifest_without_trusted_anchor")
            self.assertEqual(unanchored["n_pilot"], 8)

            from voi.data import digest
            pilot_info = identify_pilot_tracks(
                root,
                cfg,
                pilot_manifest_path=synth["pilot_manifest_path"],
                expected_pilot_sha=digest(unanchored["pilot_ids"]),
            )
            self.assertTrue(pilot_info["verified"])
            self.assertEqual(pilot_info["n_pilot"], 8)

            # Also verify reconstruction-by-checksum rejects mismatched sha on clean dataset.
            clean_root = Path(d) / "clean_data"
            _write_synthetic_gtsrb(clean_root, classes=(0, 1), tracks_per_class=8, size=16)
            with self.assertRaisesRegex(ValueError, "checksum"):
                identify_pilot_tracks(clean_root, cfg, expected_pilot_sha="0" * 64)

            pool, _, rare_df, split_sum = build_proposal_manifest(valid_df, pilot_info, cfg, exclusions_df=excl_df)
            pilot_set = set(pilot_info["pilot_ids"])
            self.assertTrue(set(pool["track_id"]).isdisjoint(pilot_set))
            self.assertEqual(sum(split_sum["fold_test_sizes"].values()), len(pool))
            self.assertEqual(len(pool["tie_break_key"].unique()), len(pool))
            for f in range(3):
                role_col = f"fold_{f}_role"
                self.assertEqual(set(pool[role_col]), {"test", "backbone_train", "backbone_val", "dev_fit", "dev_cal"})

            # Check rare class count 1-4 handling logs exceptions without dropping tracks.
            tiny = valid_df.iloc[:3].copy()
            tiny["class_id"] = 42
            tiny["track_id"] = [f"00042_{i:05d}" for i in range(3)]
            tiny["frame0_pixel_sha"] = [f"tiny_f0_{i}" for i in range(3)]
            tiny["frame15_pixel_sha"] = [f"tiny_f15_{i}" for i in range(3)]
            tiny_pool, _, tiny_rare, _ = build_proposal_manifest(
                pd.concat([valid_df, tiny], ignore_index=True), pilot_info, cfg
            )
            self.assertIn(42, set(tiny_pool["class_id"]))
            self.assertTrue((tiny_rare["class_id"] == 42).any())

    def test_proposal_cache_and_checkpoint_rejects_wrong_fold_or_pilot(self):
        from voi.backbone import cached_fold_frames, fold_checkpoint_meta, prepare_fold_model, validate_fold_cache_file
        from voi.proposal_pipeline import create_synthetic_proposal_dataset, make_proposal_config

        cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            fold_dir = Path(d) / "fold_0"
            create_synthetic_proposal_dataset(root, n_classes=2, tracks_per_class=6, seed=17)
            from voi.data import inventory_tracks
            valid_df, _, _, _ = inventory_tracks(root, cfg)
            tr_fit = valid_df.iloc[:4].reset_index(drop=True)
            tr_val = valid_df.iloc[4:6].reset_index(drop=True)
            inf_tbl = valid_df.iloc[6:10].reset_index(drop=True)

            meta0 = fold_checkpoint_meta(
                cfg, fold_id=0, seed=17, train_ids=tr_fit.track_id.tolist(),
                val_ids=tr_val.track_id.tolist(), code_sha="c1", config_sha="cfg1", data_sha="d1",
            )
            model, ckpt_sha, _, _ = prepare_fold_model(
                root, tr_fit, tr_val, cfg, 0, 17, meta0, torch.device("cpu"), fold_dir, lambda *_: None
            )
            # Wrong fold metadata must raise when loading the saved checkpoint.
            meta1 = fold_checkpoint_meta(
                cfg, fold_id=1, seed=17, train_ids=tr_fit.track_id.tolist(),
                val_ids=tr_val.track_id.tolist(), code_sha="c1", config_sha="cfg1", data_sha="d1",
            )
            with self.assertRaisesRegex(ValueError, "Incompatible fold checkpoint"):
                prepare_fold_model(
                    root, tr_fit, tr_val, cfg, 1, 17, meta1, torch.device("cpu"), fold_dir, lambda *_: None
                )

            ident = {"checkpoint_sha": ckpt_sha}
            cached_fold_frames(root, inf_tbl, model, torch.device("cpu"), cfg, fold_dir / "cache", ident, 0, 0, "clean", lambda: None)
            npz_path = next((fold_dir / "cache").glob("f0_frame0_clean_*.npz"))
            row_sha = np.load(npz_path, allow_pickle=False)["row_order_sha"].item()
            key_hex = np.load(npz_path, allow_pickle=False)["key"].item()
            with self.assertRaisesRegex(ValueError, "fold mismatch"):
                validate_fold_cache_file(npz_path, key_hex, expected_fold=1, expected_row_order_sha=row_sha, n_rows=len(inf_tbl))
            with self.assertRaisesRegex(ValueError, "key mismatch"):
                validate_fold_cache_file(npz_path, "pilot_bad_key", expected_fold=0, expected_row_order_sha=row_sha, n_rows=len(inf_tbl))

    def test_proposal_anonymous_tiebreak_all_routers_and_invariants(self):
        from voi.data import anonymous_tie_key
        from voi.fixed_budget import compare_router_pair_fixed_budget, evaluate_proposal_fixed_budget, verify_proposal_invariants
        from voi.policies import build_proposal_online_rules
        from voi.proposal_pipeline import make_proposal_config
        from voi.routers import PROPOSAL_ALL_ROUTERS, PROPOSAL_LEARNED_ROUTERS, compute_fusion_targets, extract_frame0_features, fit_proposal_routers

        cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
        rng = np.random.default_rng(99)
        n_fit, n_cal, n_test = 30, 20, 20
        n_tot = n_fit + n_cal + n_test
        z0 = rng.normal(size=(n_tot, 43)).astype(np.float32)
        z15 = rng.normal(size=(n_tot, 43)).astype(np.float32)
        y = np.arange(n_tot) % 43
        roi = rng.uniform(3.5, 7.5, size=n_tot)
        crop = roi + rng.normal(scale=0.1, size=n_tot)
        tids = [f"00000_{i:05d}" for i in range(n_tot)]

        # Check anonymous tie key is invariant to class and row order.
        t_keys = [anonymous_tie_key(t, 202604) for t in tids]
        feat = extract_frame0_features(z0, log_roi_area=roi, log_crop_area=crop)
        self.assertNotIn("class_id", feat.columns)
        targ = compute_fusion_targets(z0, z15, y, fusion_mode="mean")
        df_all = pd.concat([
            pd.DataFrame({"track_id": tids, "class_id": y, "tie_break_key": t_keys, "condition": "clean_clean", "fold": 0}),
            feat,
            targ,
        ], axis=1)

        dev_fit = df_all.iloc[:n_fit].reset_index(drop=True)
        dev_cal = df_all.iloc[n_fit:n_fit + n_cal].reset_index(drop=True)
        test_df = df_all.iloc[n_fit + n_cal:].reset_index(drop=True)
        # Force tied scores on dev_cal and test to verify identical anonymous tie-break across calibration & offline.
        test_tied = test_df.copy()
        test_tied["max_prob"] = 0.5
        test_tied["margin"] = 0.2
        bundle, alpha_recs = fit_proposal_routers(dev_fit, dev_cal, cfg, fold=0, seed=17)
        self.assertEqual(len(alpha_recs), len(PROPOSAL_LEARNED_ROUTERS) * len(cfg["proposal"]["alpha_grid"]))

        sc_map = bundle.score_frame0(test_tied)
        for k_name, arr in sc_map.items():
            test_tied[f"score_{k_name}"] = arr
        # Verify offline top-k and Rule tie-break agree on tied scores.
        cal_sc = bundle.score_frame0(dev_cal)
        for k_name, arr in cal_sc.items():
            dev_cal[f"score_{k_name}"] = arr
        rules = build_proposal_online_rules(dev_cal, cfg, router_keys=("confidence", "margin", "g0", "g1_roi"))
        for rule in rules:
            if rule.base_router() in ("confidence", "margin", "g0", "g1_roi"):
                _, def_off, _ = offline_outcomes(rule, test_tied, bundle, seed=17)
                for idx, row in enumerate(test_tied.itertuples(index=False)):
                    x = np.array([[row.max_prob, row.margin, row.norm_entropy]], dtype=np.float64)
                    self.assertEqual(
                        rule.defer(x, None, row.log_roi_area, row.track_id, bundle, False,
                                   tie_key=row.tie_break_key, log_crop_area=row.log_crop_area),
                        bool(def_off[idx]),
                    )

        # Verify all proposal invariants on non-tied test_df.
        sc_clean = bundle.score_frame0(test_df)
        for k_name, arr in sc_clean.items():
            test_df[f"score_{k_name}"] = arr
        inv = verify_proposal_invariants(test_df, router_keys=PROPOSAL_ALL_ROUTERS, budget=0.10, group_col="fold")
        self.assertTrue(inv["all_passed"])
        cmp_res = compare_router_pair_fixed_budget(test_df, "g1_roi", "margin", budget=0.10, condition="clean_clean")
        self.assertEqual(cmp_res["only_a_selected"], cmp_res["only_b_selected"])
        fixed_res = evaluate_proposal_fixed_budget(test_df, budgets=(0.10,), router_keys=PROPOSAL_ALL_ROUTERS)
        self.assertEqual(len(fixed_res), len(PROPOSAL_ALL_ROUTERS) + 2)

    def test_proposal_rq2_dual_oracle_hand_fixtures(self):
        from voi.fixed_budget import evaluate_rq2_dual_oracle

        # Fixture 1: strict inequality Oracle_separate > Oracle_shared > Margin at k=2 (N=4, 50%) with identical F0.
        # All 4 tracks have p0 wrong (p0=1, y=0).
        # Track 0: g_a=+1, g_b=0  (avg 0.5)
        # Track 1: g_a=0,  g_b=+1 (avg 0.5)
        # Track 2: g_a=+1, g_b=+1 (avg 1.0)
        # Track 3: g_a=0,  g_b=0  (avg 0.0), Margin picks (2, 3) -> avg gain = 0.5*(1+1)/4 = +0.25 (25.0 pp).
        # Oracle shared picks Track 2 + one of {0,1} -> avg gain = 0.5*(2+1)/4 = +0.375 (37.5 pp).
        # Oracle separate picks (0, 2) on cond_a and (1, 2) on cond_b -> avg gain = +0.50 (50.0 pp).
        rows = []
        gains_a = [1, 0, 1, 0]
        gains_b = [0, 1, 1, 0]
        margins = [0.8, 0.7, 0.2, 0.1]  # smallest margin = highest priority -> tracks 3, 2
        for cond, gains in [("clean_clean", gains_a), ("clean_blur", gains_b)]:
            for i in range(4):
                y = 0
                p0 = 1
                pf = 0 if gains[i] == 1 else 1
                rows.append({
                    "fold": 0, "condition": cond, "track_id": f"t_{i}", "tie_break_key": f"k_{i}",
                    "class_id": y, "p0": p0, "pf": pf, "max_prob": 0.5, "margin": margins[i], "norm_entropy": 0.5,
                    "score_confidence": -0.5, "score_margin": -margins[i], "score_g0": -margins[i], "score_g1_roi": -margins[i],
                })
        df_strict = pd.DataFrame(rows)
        pooled_s, _ = evaluate_rq2_dual_oracle(
            df_strict, condition_pairs=(("clean_clean", "clean_blur"),), router_keys=("margin",), budget=0.50
        )
        r = pooled_s.iloc[0]
        self.assertGreater(r["acc_oracle_separate_pct"], r["acc_oracle_shared_pct"])
        self.assertGreater(r["acc_oracle_shared_pct"], r["acc_router_pct"])
        self.assertAlmostEqual(r["gap_shared_to_separate_pp"], 12.5, places=6)
        self.assertAlmostEqual(r["gap_router_to_shared_pp"], 12.5, places=6)

        # Fixture 2: equal case (cond_a == cond_b -> Oracle_separate == Oracle_shared).
        df_eq = df_strict[df_strict["condition"] == "clean_clean"].copy()
        df_eq2 = df_eq.copy()
        df_eq2["condition"] = "clean_blur"
        pooled_eq, _ = evaluate_rq2_dual_oracle(
            pd.concat([df_eq, df_eq2], ignore_index=True),
            condition_pairs=(("clean_clean", "clean_blur"),), router_keys=("margin",), budget=0.50
        )
        self.assertAlmostEqual(pooled_eq.iloc[0]["gap_shared_to_separate_pp"], 0.0, places=9)

        # Fixture 3: mismatched F0 prediction between paired conditions must raise AssertionError.
        df_bad = df_strict.copy()
        df_bad.loc[(df_bad["condition"] == "clean_blur") & (df_bad["track_id"] == "t_0"), "p0"] = 2
        with self.assertRaisesRegex(AssertionError, "Frame-0 mismatch"):
            evaluate_rq2_dual_oracle(df_bad, condition_pairs=(("clean_clean", "clean_blur"),), router_keys=("margin",), budget=0.50)

    def test_proposal_oof_bootstrap_pooled_and_holm(self):
        from voi.report import paired_oof_bootstrap, paired_rq2_oracle_bootstrap

        # Unequal fold sizes: fold 0 has 10 tracks, fold 1 has 20 tracks (total N=30).
        rows = []
        for f, n_f in [(0, 10), (1, 20)]:
            for cond in ("clean_clean", "clean_blur"):
                for i in range(n_f):
                    y = 0
                    p0 = 1
                    pf = 0 if i < 4 else 1
                    rows.append({
                        "fold": f,
                        "condition": cond,
                        "track_id": f"f{f}_{i:03d}",
                        "tie_break_key": f"{f:02d}_{i:04d}",
                        "class_id": y,
                        "p0": p0,
                        "pf": pf,
                        "max_prob": 0.5,
                        "margin": 0.9 if i < 2 else 0.1,
                        "norm_entropy": 0.5,
                        "score_confidence": 0.1,
                        "score_margin": -0.9 if i < 2 else -0.1,
                        "score_g0": 0.5 if i < 2 else -0.5,
                        "score_g1_roi": 1.0 if i < 2 else -1.0,
                    })
        oof = pd.DataFrame(rows)
        boot_df = paired_oof_bootstrap(
            oof,
            contrasts=[
                ("g1_roi", "margin", "H1", "primary"),
                ("g1_roi", "g0", "ROI", "secondary"),
                ("g0", "margin", "G0", "secondary"),
            ],
            condition="clean_clean",
            budget=0.10,
            n_bootstrap=60,
            bootstrap_seed=17,
        )
        self.assertEqual(int(boot_df["n_tracks"].iloc[0]), 30)
        h1 = boot_df[boot_df["family"] == "primary"].iloc[0]
        # Fold 0 (k=1): g1_roi picks i=0 (+1), margin picks i=2 (+1) -> diff=0.
        # Fold 1 (k=2): g1_roi picks i=0,1 (+2), margin picks i=2,3 (+2) -> diff=0.
        self.assertAlmostEqual(h1["diff_pp"], 0.0)
        self.assertTrue(np.isnan(h1["p_holm"]))
        sec = boot_df[boot_df["family"] == "secondary"]
        self.assertTrue(sec["p_holm"].notna().all())

        rq2_boot = paired_rq2_oracle_bootstrap(
            oof, condition_pairs=(("clean_clean", "clean_blur"),), routers=("margin", "g1_roi"),
            budget=0.10, n_bootstrap=40, bootstrap_seed=17
        )
        self.assertEqual(len(rq2_boot), 2)
        self.assertTrue((rq2_boot["acc_oracle_separate_pct"] >= rq2_boot["acc_oracle_shared_pct"] - 1e-9).all())

    def test_proposal_rq3_online_spies_and_timely_metrics(self):
        from voi.report import summarize_rq3_online
        from voi.routers import ProposalRouterBundle
        from voi.routers import FastLinear

        cfg = dict(image_size=16, normalize_mean=[0] * 3, normalize_std=[1] * 3, local_contrast_window=3)
        conv = torch.nn.Conv2d(3, 4, kernel_size=1, bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[0, 0, 0, 0] = 1.0
            conv.weight[1, 1, 0, 0] = 1.0
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), conv, torch.nn.Flatten()).eval()

        bundle = ProposalRouterBundle(
            predictors={"g1_roi": FastLinear(weights=[0.0, 0.0, 0.0, 1.0], bias=0.0)},
            selected_alphas={"g1_roi": 1.0},
            fold=0,
            seed=17,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            Image.new("RGB", (16, 16), (200, 10, 0)).save(path / "f0.png")
            Image.new("RGB", (16, 16), (10, 200, 0)).save(path / "f15.png")
            online = Online(path, model, torch.device("cpu"), cfg)

            # g1_roi early exit (score = 3.0 <= cutoff 5.0): 1 read, 1 infer, 0 quality, 0 read15.
            r_early = Rule("g1_roi__mean", family="defer1", router="g1_roi", cutoff=5.0, tie_id="zzz",
                           use_budget_cutoff=True, use_tie_key=True)
            tp = TrackPaths("t1", "f0.png", "must-not-open.png", log_roi_area=3.0, condition="clean_clean", tie_break_key="aaa")
            with patch("voi.benchmark.quality", wraps=quality) as q_spy, patch.object(
                online, "read", wraps=online.read
            ) as read_spy, patch.object(online, "infer", wraps=online.infer) as infer_spy:
                res_early = online.track(tp, ("clean", "clean"), r_early, bundle)
            self.assertEqual((q_spy.call_count, read_spy.call_count, infer_spy.call_count, res_early["n_cnn_passes"], res_early["n_read15"]),
                             (0, 1, 1, 1, 0))

            # frame15 uses 1 CNN pass and 0% timely at Milestone 0.
            tp15 = TrackPaths("t1", "must-not-open.png", "f15.png", log_roi_area=3.0, condition="clean_clean", tie_break_key="aaa")
            with patch.object(online, "read", wraps=online.read) as r15_spy, patch.object(
                online, "infer", wraps=online.infer
            ) as i15_spy:
                res_f15 = online.track(tp15, ("clean", "clean"), Rule("frame15", family="fixed", router="frame15"), bundle)
            self.assertEqual((r15_spy.call_count, i15_spy.call_count, res_f15["n_cnn_passes"], res_f15["n_read15"]), (1, 1, 1, 1))

            rq3_df, _ = summarize_rq3_online(pd.DataFrame([
                {"fold": 0, "condition": "clean_clean", "policy": "frame15", "router": "frame15",
                 "correct": True, "defer": True, "n_cnn_passes": 1, "latency_ms": 1.0},
                {"fold": 0, "condition": "clean_clean", "policy": "g1_roi__mean", "router": "g1_roi",
                 "correct": True, "defer": False, "n_cnn_passes": 1, "latency_ms": 0.9},
            ]))
            f15_row = rq3_df[rq3_df["policy"] == "frame15"].iloc[0]
            self.assertAlmostEqual(f15_row["timely_acc_m0_pct"], 0.0)
            self.assertAlmostEqual(f15_row["timely_acc_m15_pct"], 100.0)
            self.assertAlmostEqual(f15_row["cnn_passes_per_track"], 1.0)

    def test_proposal_pilot_clean_replay_and_tiebreak_diff(self):
        from voi.proposal_pipeline import create_synthetic_proposal_dataset, make_proposal_config, run_pilot_clean_replay

        cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            out_dir = Path(d) / "out"
            synth = create_synthetic_proposal_dataset(root, n_classes=4, tracks_per_class=10, seed=17)
            pilot_man = pd.read_csv(synth["pilot_manifest_path"], dtype={"track_id": str})
            rng = np.random.default_rng(7)
            logits_override = {
                (0, "clean"): rng.normal(size=(len(pilot_man), 43)).astype(np.float32),
                (15, "clean"): rng.normal(size=(len(pilot_man), 43)).astype(np.float32),
            }
            res = run_pilot_clean_replay(
                root, cfg, out_dir, pilot_manifest_path=synth["pilot_manifest_path"],
                pool_n=32, override_clean_logits=logits_override
            )
            self.assertEqual(res["status"], "completed")
            self.assertTrue((out_dir / "pilot_replay/pilot_clean_k26.csv").is_file())
            self.assertTrue((out_dir / "pilot_replay/pilot_tiebreak_replay.csv").is_file())
            self.assertTrue((out_dir / "pilot_replay/pilot_pairwise_disagreement.csv").is_file())

    def test_proposal_end_to_end_notebook_cells_and_resume(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks/run_voi_defer.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 7)

        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "proposal_smoke"
            env_patch = {
                "VOI_RUN_MODE": "smoke_test",
                "VOI_SMOKE_DATA_MODE": "synthetic",
                "VOI_PROPOSAL_OUT": str(out_dir),
                "VOI_SKIP_PIP_INSTALL": "1",
            }
            with patch.dict("os.environ", env_patch):
                ns = {"__name__": "__main__"}
                for cell in code_cells:
                    exec("".join(cell["source"]), ns)

            for fname in (
                "manifest.csv", "inventory_exclusions.csv", "inventory_class_counts.csv",
                "rare_class_exceptions.csv", "protocol_lock.json", "pilot_audit.json",
                "seed17_regression_check.json", "oof_tracks.parquet", "oof_tracks_all_seeds.parquet",
                "rq1_error_breakdown.csv", "rq1_fold_contrasts.csv",
                "rq1_roi_vs_confidence_overlap.csv", "rq1_table5_overlap_display.csv",
                "rq1_budget_sensitivity_contrasts.csv",
                "rq1_multiseed_contrasts.csv", "rq1_multiseed_bootstrap_contrasts.csv",
                "rq1_roi_size_stratification_summary.csv", "rq1_roi_interaction_contrasts.csv",
                "rq1_paired_disagreement_power.csv", "table_rq3_f0_f15_tradeoff.csv",
                "rq3_early_exit_tradeoff_curve.csv",
                "table1_data_split.csv", "table2_clean_accuracy.csv",
                "figure1_dual_oracle_bounds.png", "figure2_timely_accuracy_cost.png",
                "figure_seed_stability_contrasts.png", "figure_early_exit_tradeoff.png",
                "proposal_summary.md", "eta_estimate.json", "status.json",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing proposal output: {fname}")

            bd_df = pd.read_csv(out_dir / "rq1_error_breakdown.csv")
            self.assertTrue(
                ((bd_df["router_a"] == "g1_roi") & (bd_df["router_b"] == "confidence")).any(),
                "Expected g1_roi vs confidence row in rq1_error_breakdown.csv",
            )

            status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
            self.assertTrue(status["complete"])

            # Incomplete fold status check: remove folds/seed_17/fold_2/fold_done.json -> stage5 reports complete=False.
            done2 = out_dir / "folds/seed_17/fold_2/fold_done.json"
            done2_backup = done2.read_text(encoding="utf-8")
            done2.unlink()
            from voi.proposal_pipeline import stage5_verify_and_export
            inc = stage5_verify_and_export(ns["ctx"], ns["s1"], ns["s2"], ns["s3"], ns["s4"])
            self.assertFalse(inc["complete"])
            self.assertEqual(inc["missing_folds"], [2])
            done2.write_text(done2_backup, encoding="utf-8")

    def test_review_full_rejects_empty_pilot_and_wrong_261_list(self):
        from voi.data import digest, identify_pilot_tracks, scan_tracks_pre_dedup
        from voi.proposal_pipeline import (
            create_synthetic_proposal_dataset,
            stage0_setup_and_provenance,
            stage1_inventory_pilot_and_lock,
        )

        cfg_path = Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            synth = create_synthetic_proposal_dataset(root, n_classes=4, tracks_per_class=12, seed=17)
            valid_pilot = pd.read_csv(synth["pilot_manifest_path"], dtype={"track_id": str})
            expected_ids = sorted(valid_pilot[valid_pilot["split"] == "eval"]["track_id"].tolist())
            expected_count = len(expected_ids)
            expected_sha = digest(expected_ids)

            # 1) Manifest with valid columns but 0 eval rows must be rejected.
            empty_eval_path = Path(d) / "empty_eval.csv"
            no_eval = valid_pilot.copy()
            no_eval["split"] = "train"
            no_eval.to_csv(empty_eval_path, index=False)
            with self.assertRaisesRegex(ValueError, "0 split=eval"):
                identify_pilot_tracks(root, {}, pilot_manifest_path=empty_eval_path)

            ctx_empty = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_empty",
                config_path=cfg_path,
                pilot_manifest_path=empty_eval_path,
                device_str="cpu",
            )
            ctx_empty["cfg"]["proposal"]["expected_pilot_count"] = expected_count
            with self.assertRaisesRegex(ValueError, "0 split=eval"):
                stage1_inventory_pilot_and_lock(ctx_empty)

            # 2) Manifest with exact expected_count=8 IDs (without full=261 count error) but WRONG list vs trusted sha.
            wrong_list = valid_pilot.copy()
            wrong_list["split"] = "train"
            # Pick the LAST 2 tracks per class as eval instead of the FIRST 2 tracks per class.
            for _, grp in wrong_list.groupby("class_id", sort=True):
                wrong_list.loc[grp.index[-2:], "split"] = "eval"
            wrong_list_path = Path(d) / "wrong_list.csv"
            wrong_list.to_csv(wrong_list_path, index=False)
            ctx_wrong = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_wrong_list",
                config_path=cfg_path,
                pilot_manifest_path=wrong_list_path,
                pilot_ids_sha=expected_sha,
                device_str="cpu",
            )
            ctx_wrong["cfg"]["proposal"]["expected_pilot_count"] = expected_count
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                stage1_inventory_pilot_and_lock(ctx_wrong)

            # 3) Manifest missing 261 count in full mode (using default expected_pilot_count=261) must be rejected.
            ctx_bad_cnt = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_bad_cnt",
                config_path=cfg_path,
                pilot_manifest_path=synth["pilot_manifest_path"],
                device_str="cpu",
            )
            with self.assertRaisesRegex(ValueError, "Expected exactly 261"):
                stage1_inventory_pilot_and_lock(ctx_bad_cnt)

            # 4) Valid pilot manifest matching expected_count & sha succeeds and records all IDs pre-dedup.
            ctx_ok = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_ok",
                config_path=cfg_path,
                pilot_manifest_path=synth["pilot_manifest_path"],
                pilot_ids_sha=expected_sha,
                device_str="cpu",
            )
            ctx_ok["cfg"]["proposal"]["expected_pilot_count"] = expected_count
            s1_ok = stage1_inventory_pilot_and_lock(ctx_ok)
            self.assertEqual(s1_ok["pilot_info"]["n_pilot"], expected_count)
            excl_ids = pd.read_csv(Path(d) / "out_ok/pilot_excluded_ids.csv", dtype={"track_id": str})
            self.assertEqual(sorted(excl_ids["track_id"].tolist()), expected_ids)
            self.assertTrue(excl_ids["in_pre_dedup_inventory"].all())

    def test_review_pilot_duplicate_image_excluded_both_id_orders(self):
        from voi.data import build_proposal_manifest, identify_pilot_tracks, scan_tracks_pre_dedup
        from voi.proposal_pipeline import make_proposal_config

        cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
        for pilot_is_larger in (False, True):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / "data"
                df = _write_synthetic_gtsrb(root, classes=(0, 1), tracks_per_class=8, size=16)
                # Duplicate pixel images of track 00000_00000 onto track 00000_00007.
                for frame in (0, 15):
                    src = root / f"Train/0/00000_00000_{frame:05d}.png"
                    dst = root / f"Train/0/00000_00007_{frame:05d}.png"
                    with Image.open(src) as im:
                        im.save(dst)

                # Build historical manifest with either 00000_00000 (smaller ID) or 00000_00007 (larger ID) as pilot.
                pilot_tid = "00000_00007" if pilot_is_larger else "00000_00000"
                other_tid = "00000_00000" if pilot_is_larger else "00000_00007"
                man_rows = []
                for cls in (0, 1):
                    for trk in range(8):
                        tid = f"{cls:05d}_{trk:05d}"
                        sp = "eval" if tid in (pilot_tid, "00001_00000") else "train"
                        man_rows.append({
                            "class_id": cls,
                            "track_id": tid,
                            "frame0": f"Train/{cls}/{tid}_00000.png",
                            "frame15": f"Train/{cls}/{tid}_00015.png",
                            "log_roi_area": float(np.log(12 * 12)),
                            "split": sp,
                        })
                man_path = Path(d) / "pilot_manifest.csv"
                pd.DataFrame(man_rows).to_csv(man_path, index=False)

                pre_df, pre_excl, _ = scan_tracks_pre_dedup(root, cfg)
                pilot_info = identify_pilot_tracks(root, cfg, pilot_manifest_path=man_path, pre_dedup_df=pre_df)
                pool, all_excl, _, _ = build_proposal_manifest(
                    pre_df, pilot_info, cfg, exclusions_df=pre_excl, pre_dedup_df=pre_df
                )

                pool_ids = set(pool["track_id"].astype(str))
                self.assertNotIn(pilot_tid, pool_ids)
                self.assertNotIn(other_tid, pool_ids)
                pilot_hashes = set(pilot_info["pilot_pixel_hashes"])
                pool_hashes = set(pool["frame0_pixel_sha"]) | set(pool["frame15_pixel_sha"])
                self.assertEqual(len(pilot_hashes & pool_hashes), 0)
                dup_rows = all_excl[(all_excl["track_id"] == other_tid) & (all_excl["reason"] == "duplicate_of_pilot_image")]
                self.assertEqual(len(dup_rows), 1)

    def test_review_pilot_replay_row_order_alignment_and_tamper_rejection(self):
        from voi.proposal_pipeline import make_proposal_config, run_pilot_clean_replay

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            old_out = Path(d) / "old_run"
            _write_synthetic_gtsrb(root, classes=(0, 1), tracks_per_class=8, size=16)

            base_cfg = {
                "seeds": [17], "split_seed": 17, "dev_fit_fraction": 0.15, "dev_cal_fraction": 0.15,
                "eval_fraction": 0.20, "train_val_fraction": 0.25, "image_size": 16, "crop": "full_frame",
                "normalize_mean": [0.485, 0.456, 0.406], "normalize_std": [0.229, 0.224, 0.225],
                "fusion": "mean_logits", "fusion_modes": ["mean"], "primary_fusion": "mean",
                "tau_grid": [1.0], "tau_tune_scope": "always_both", "early_stop_oracle": False,
                "include_legacy_policies": False, "corruption_version": "pil-v2", "gaussian_radius": 1.6,
                "motion_width": 5, "epochs": 1, "early_stopping_patience": 1, "batch_size": 4,
                "learning_rate": 0.0003, "weight_decay": 0.0001, "amp": False, "imagenet": False,
                "folds": 2, "ridge_alpha": 1.0, "alpha_grid": [0.1, 1.0], "cost_per_ms": 0.001,
                "lambda_grid": [0.001], "acquire_budget": 0.10, "defer_budget": 0.10,
                "sensitivity_budgets": [0.10], "local_contrast_window": 3, "bootstrap_samples": 10,
                "profile_tracks": 2, "cal_timing_repeats": 1, "online_warmup": 1, "hours": 1,
                "report_reserve_hours": 0.1, "optional_throughput": False,
            }
            cfg_p = Path(d) / "base.yaml"
            cfg_p.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
            run(data=root, out=old_out, config=cfg_p, device="cpu")

            prop_cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
            prop_cfg["image_size"] = 16

            # 1) Replay with original manifest row order.
            out_orig = Path(d) / "replay_orig"
            res_orig = run_pilot_clean_replay(root, prop_cfg, out_orig, old_results_dir=old_out)
            self.assertEqual(res_orig["status"], "completed")
            self.assertEqual(res_orig["source_mode"], "reused_historical_logits")

            # 2) Replay with reversed external pilot_manifest.csv rows while old_results is intact:
            # must realign logits by track_id and match original pilot_clean_k26.csv identically.
            old_man = pd.read_csv(old_out / "manifest.csv", dtype={"track_id": str})
            rev_man_path = Path(d) / "reversed_pilot_manifest.csv"
            old_man.iloc[::-1].reset_index(drop=True).to_csv(rev_man_path, index=False)
            out_rev = Path(d) / "replay_rev"
            res_rev = run_pilot_clean_replay(
                root, prop_cfg, out_rev, old_results_dir=old_out, pilot_manifest_path=rev_man_path
            )
            self.assertEqual(res_rev["status"], "completed")
            self.assertEqual(res_rev["source_mode"], "reused_historical_logits")
            pd.testing.assert_frame_equal(
                pd.read_csv(out_orig / "pilot_replay/pilot_clean_k26.csv"),
                pd.read_csv(out_rev / "pilot_replay/pilot_clean_k26.csv"),
            )

            # 3) If old_results/manifest.csv itself is shuffled (checksum mismatch vs provenance.json),
            # cache MUST be strictly rejected rather than silently pairing wrong logits.
            old_man.iloc[::-1].reset_index(drop=True).to_csv(old_out / "manifest.csv", index=False)
            out_tamper = Path(d) / "replay_tamper"
            res_tamper = run_pilot_clean_replay(root, prop_cfg, out_tamper, old_results_dir=old_out)
            self.assertEqual(res_tamper["status"], "pilot_artifacts_unavailable")
            self.assertIn("mismatch", res_tamper["reason"])

    def test_review2_261_swapped_id_rejected_without_anchor_and_roundtrip_manifest_sha(self):
        from voi.data import COLUMNS, digest, identify_pilot_tracks, read_manifest_csv, scan_tracks_pre_dedup
        from voi.proposal_pipeline import (
            _load_pilot_clean_logits,
            make_proposal_config,
            save_json,
            stage0_setup_and_provenance,
            stage1_inventory_pilot_and_lock,
        )

        cfg_path = Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml"
        prop_cfg = make_proposal_config("full", cfg_path)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            old_dir = Path(d) / "old_results"
            old_dir.mkdir(parents=True, exist_ok=True)
            rows_csv = []
            man_rows = []
            # 300 tracks across 3 classes with 300 distinct ROI box sizes to exercise float64 round-trip precision.
            for idx in range(300):
                cls = idx % 3
                trk = idx
                tid = f"{cls:05d}_{trk:05d}"
                (root / f"Train/{cls}").mkdir(parents=True, exist_ok=True)
                w_box = 11 + (idx % 37)
                h_box = 13 + (idx // 7)
                for frame in (0, 15):
                    nm = f"Train/{cls}/{tid}_{frame:05d}.png"
                    arr = np.full((16, 16, 3), (idx * 17 + frame) % 256, dtype=np.uint8)
                    arr[0, 0, 0] = idx % 256
                    arr[0, 1, 1] = (idx // 256) % 256
                    arr[0, 2, 2] = frame
                    Image.fromarray(arr).save(root / nm)
                    rows_csv.append((cls, nm, 2, 2, 2 + w_box, 2 + h_box))
                sp = "eval" if idx < 261 else "train"
                man_rows.append({
                    "class_id": cls,
                    "track_id": tid,
                    "frame0": f"Train/{cls}/{tid}_00000.png",
                    "frame15": f"Train/{cls}/{tid}_00015.png",
                    "log_roi_area": float(np.log(float(w_box) * float(h_box))),
                    "split": sp,
                })

            pd.DataFrame(rows_csv, columns=["ClassId", "Path", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]).to_csv(
                root / "Train.csv", index=False
            )
            orig_man = pd.DataFrame(man_rows, columns=COLUMNS)
            orig_sha = digest(orig_man[COLUMNS].to_dict("records"))
            orig_man.to_csv(old_dir / "manifest.csv", index=False)

            # Verify read_manifest_csv preserves exact float64 round-trip SHA across all 300 ROI sizes.
            roundtrip_man = read_manifest_csv(old_dir / "manifest.csv")
            self.assertEqual(digest(roundtrip_man[COLUMNS].to_dict("records")), orig_sha)

            # Build historical provenance, protocol, and dummy clean logits cache for replay check.
            ckpt_sha = "abc123"
            old_prov = {
                "identity": "old_run_id",
                "config_sha": "cfg_sha",
                "manifest_sha": orig_sha,
                "checkpoints": {"17": {"sha256": ckpt_sha}},
            }
            old_proto = {"config": {k: prop_cfg[k] for k in ("image_size", "crop", "normalize_mean", "normalize_std", "corruption_version")}}
            save_json(old_dir / "provenance.json", old_prov)
            save_json(old_dir / "protocol.json", old_proto)
            cache_dir = old_dir / "cache/17"
            cache_dir.mkdir(parents=True, exist_ok=True)
            old_key = {
                "run": old_prov["identity"],
                "config": old_prov["config_sha"],
                "split": orig_sha,
                "seed": 17,
                "checkpoint": ckpt_sha,
                "corruption": prop_cfg["corruption_version"],
                "features": "roi-lap-lc-v1",
            }
            rng = np.random.default_rng(5)
            for frame in (0, 15):
                k_hex = digest([old_key, frame, "clean"])
                np.savez(cache_dir / f"{k_hex}.npz", key=k_hex, logits=rng.normal(size=(300, 43)).astype(np.float32), q=np.zeros((300, 3)))

            # Check A: Valid 261 manifest + old_results succeeds in full mode AND cache replay without false SHA mismatch.
            ctx_ok = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_ok",
                config_path=cfg_path,
                old_results_dir=old_dir,
                pilot_manifest_path=old_dir / "manifest.csv",
                device_str="cpu",
            )
            s1_ok = stage1_inventory_pilot_and_lock(ctx_ok)
            self.assertTrue(s1_ok["pilot_info"]["verified"])
            self.assertEqual(s1_ok["pilot_info"]["n_pilot"], 261)
            loaded_logits, mode_tag = _load_pilot_clean_logits(root, roundtrip_man, prop_cfg, old_dir, None, torch.device("cpu"))
            self.assertEqual(mode_tag, "reused_historical_logits")
            self.assertIsNotNone(loaded_logits)

            # Check B: Swap 1 eval ID with 1 train ID (still 261 eval IDs!) and pass ONLY pilot_manifest_path (no sha, no old_results):
            # identify_pilot_tracks MUST return verified=False and full stage1 MUST reject it.
            swapped = orig_man.copy()
            swapped.loc[0, "split"] = "train"
            swapped.loc[261, "split"] = "eval"
            swapped_path = Path(d) / "swapped_261.csv"
            swapped.to_csv(swapped_path, index=False)

            pre_df, _, _ = scan_tracks_pre_dedup(root, prop_cfg)
            info_swapped = identify_pilot_tracks(
                root, prop_cfg, pilot_manifest_path=swapped_path, pre_dedup_df=pre_df, require_expected_count=True
            )
            self.assertFalse(info_swapped["verified"])
            self.assertEqual(info_swapped["status"], "unverified_manifest_without_trusted_anchor")

            ctx_unanchored = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_unanchored",
                config_path=cfg_path,
                pilot_manifest_path=swapped_path,
                device_str="cpu",
            )
            with self.assertRaisesRegex(ValueError, "VOI_PILOT_IDS_SHA"):
                stage1_inventory_pilot_and_lock(ctx_unanchored)

            # Check C: With expected_pilot_sha or old_results_dir, swapped 261 manifest is also explicitly rejected.
            orig_eval_sha = digest(sorted(orig_man[orig_man["split"] == "eval"]["track_id"].tolist()))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                identify_pilot_tracks(
                    root, prop_cfg, pilot_manifest_path=swapped_path, expected_pilot_sha=orig_eval_sha, require_expected_count=True
                )
            with self.assertRaisesRegex(ValueError, "differ from"):
                identify_pilot_tracks(
                    root, prop_cfg, pilot_manifest_path=swapped_path, old_results_dir=old_dir, require_expected_count=True
                )

    def test_proposal_legacy_seed_pilot_reconstruction_in_full_mode(self):
        from voi.proposal_pipeline import (
            setup_notebook_run,
            stage0_setup_and_provenance,
            stage1_inventory_pilot_and_lock,
        )

        cfg_path = Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            _write_synthetic_gtsrb(root, classes=(0, 1, 2), tracks_per_class=10, size=16)

            # Without reconstruct_pilot_from_legacy_seed, full mode still requires external pilot anchor.
            ctx_strict = stage0_setup_and_provenance(
                run_mode="full",
                data_path=root,
                out_dir=Path(d) / "out_strict",
                config_path=cfg_path,
                reconstruct_pilot_from_legacy_seed=False,
                device_str="cpu",
            )
            ctx_strict["cfg"]["proposal"]["expected_pilot_count"] = 6
            with self.assertRaisesRegex(ValueError, "VOI_PILOT_IDS_SHA"):
                stage1_inventory_pilot_and_lock(ctx_strict)

            # With setup_notebook_run (reconstruct_pilot_from_legacy_seed=True by default), full mode reconstructs
            # and excludes the exact legacy split_seed=17 eval tracks without external old_results/SHA.
            out_recon = Path(d) / "out_recon"
            env_patch = {
                "VOI_DATA": str(root),
                "VOI_PROPOSAL_OUT": str(out_recon),
                "VOI_OLD_RESULTS": "",
                "VOI_PILOT_MANIFEST": "",
                "VOI_PILOT_IDS_SHA": "",
                "VOI_ALLOW_UNVERIFIED_PILOT": "0",
            }
            with patch.dict("os.environ", env_patch):
                ctx_recon = setup_notebook_run(run_mode="full", repo=Path(__file__).resolve().parents[1])
            ctx_recon["cfg"]["proposal"]["expected_pilot_count"] = 6
            s1 = stage1_inventory_pilot_and_lock(ctx_recon)

            self.assertEqual(s1["pilot_info"]["status"], "reconstructed_from_legacy_seed")
            self.assertEqual(s1["pilot_info"]["n_pilot"], 6)
            self.assertEqual(len(s1["manifest_df"]), 24)
            self.assertTrue(set(s1["manifest_df"]["track_id"]).isdisjoint(set(s1["pilot_info"]["pilot_ids"])))

    def test_posthoc_rq1_fold_contrasts_overlap_and_fallbacks(self):
        from voi.fixed_budget import (
            build_budget_sensitivity_contrasts,
            build_router_pair_overlap_table,
            build_rq1_fold_contrasts,
            compare_router_pair_fixed_budget,
            evaluate_proposal_fixed_budget,
        )
        from voi.proposal_pipeline import run_posthoc_rq1_analysis
        from voi.routers import PROPOSAL_ALL_ROUTERS

        fold_sizes = {0: 349, 1: 349, 2: 348}
        rows = []
        rng = np.random.default_rng(123)
        for fold_id, n_f in fold_sizes.items():
            for idx in range(n_f):
                tid = f"{fold_id:02d}_{idx:05d}"
                # Give fold 2 lower baseline accuracy so track-weighted pooled acc != unweighted mean of fold accs.
                if fold_id < 2:
                    y = 0
                    p0 = 0 if idx >= 100 else 1
                else:
                    y = 0
                    p0 = 0 if idx >= 140 else 1

                # Assign deterministic outcomes for pf:
                # 0..49: gain = +1 (fixed error), 50..59: gain = -1 (introduced error), rest: 0.
                if idx < 50:
                    pf = 0  # p0 was 1 -> fixed (+1)
                elif idx < 60:
                    pf = 0  # p0 was 1 -> fixed (+1)
                elif idx >= 140 and idx < 150:
                    pf = 1  # p0 was 0 -> introduced (-1)
                else:
                    pf = p0

                # Craft distinct top-35 priority scores for margin, confidence, g0, g1_roi.
                base_scores = {r: -float(idx) for r in PROPOSAL_ALL_ROUTERS}

                rows.append({
                    "fold": fold_id,
                    "condition": "clean_clean",
                    "track_id": tid,
                    "tie_break_key": f"tb_{fold_id}_{idx:05d}",
                    "class_id": int(y),
                    "p0": int(p0),
                    "pf": int(pf),
                    **{f"score_{r}": float(base_scores[r] + rng.uniform(-1e-6, 1e-6)) for r in PROPOSAL_ALL_ROUTERS},
                })

        oof_df = pd.DataFrame(rows)
        # Set deterministic non-overlapping top-35 score assignments per fold:
        # Fold 0:
        #   both(g1_roi, conf): 0..24 (25 tracks: 10 fixed, 0 intro)
        #   only_roi: 25..34 (10 tracks: 3 fixed, 1 intro -> +2)
        #   only_conf: 35..44 (10 tracks: 2 fixed, 0 intro -> +2)
        #   margin: net = 16; g0: net = 14
        # Fold 1:
        #   both: 0..29 (30 tracks: 12 fixed, 0 intro)
        #   only_roi: 30..34 (5 tracks: 2 fixed, 1 intro -> +1)
        #   only_conf: 35..39 (5 tracks: 1 fixed, 0 intro -> +1)
        #   margin: net = 14; g0: net = 10
        # Fold 2:
        #   both: 0..29 (30 tracks: 9 fixed, 1 intro)
        #   only_roi: 30..34 (5 tracks: 1 fixed, 0 intro -> +1)
        #   only_conf: 35..39 (5 tracks: 2 fixed, 1 intro -> +1)
        #   margin: net = 16; g0: net = 13
        # Notice:
        #   ROI net = 12 + 13 + 9 = 34; Conf net = 12 + 13 + 9 = 34 -> diff = 0!
        #   Margin net = 16 + 14 + 16 = 46 -> ROI - Margin = -12 (non-zero across folds)
        #   g0 net = 14 + 10 + 13 = 37 -> ROI - g0 = -3
        #   ROI fixed = 13 + 14 + 10 = 37, intro = 1 + 1 + 1 = 3 -> net = 34
        #   Conf fixed = 12 + 13 + 11 = 36, intro = 0 + 0 + 2 = 2 -> net = 34
        #   So ROI fixed - Conf fixed = +1, ROI intro - Conf intro = +1, net diff = 0!
        for fold_id, cfg_f in (
            (0, {"both_n": 25, "both_fix": 10, "both_int": 0, "roi_fix": 3, "roi_int": 1, "conf_fix": 2, "conf_int": 0, "m_fix": 16, "m_int": 0, "g0_fix": 14, "g0_int": 0}),
            (1, {"both_n": 30, "both_fix": 12, "both_int": 0, "roi_fix": 2, "roi_int": 1, "conf_fix": 1, "conf_int": 0, "m_fix": 14, "m_int": 0, "g0_fix": 10, "g0_int": 0}),
            (2, {"both_n": 30, "both_fix": 9,  "both_int": 1, "roi_fix": 1, "roi_int": 0, "conf_fix": 2, "conf_int": 1, "m_fix": 16, "m_int": 0, "g0_fix": 13, "g0_int": 0}),
        ):
            m = oof_df["fold"] == fold_id
            idxs = oof_df.index[m].tolist()
            # Reset p0=0, pf=0 (gain=0) for all tracks in fold, then set explicit gain tracks.
            oof_df.loc[idxs, "class_id"] = 0
            oof_df.loc[idxs, "p0"] = 0
            oof_df.loc[idxs, "pf"] = 0
            # Make first 100 tracks in fold 0/1 and first 140 in fold 2 baseline errors (p0=1, pf=1 -> gain=0 unless changed),
            # just so fold accuracies differ across folds!
            n_base_err = 100 if fold_id < 2 else 140
            # Partition track indices cleanly:
            # 0..n_base_err-1 have p0=1, pf=1 (baseline error, gain=0 unless pf=0 -> gain=+1)
            # n_base_err..n_f-1 have p0=0, pf=0 (baseline correct, gain=0 unless pf=1 -> gain=-1)
            oof_df.loc[idxs[:n_base_err], "p0"] = 1
            oof_df.loc[idxs[:n_base_err], "pf"] = 1

            # Allocate gain=+1 tracks from [0..99] and gain=-1 tracks from [n_base_err..n_base_err+39]
            fix_pool = iter(idxs[:n_base_err])
            int_pool = iter(idxs[n_base_err:n_base_err + 40])
            zero_pool = iter(idxs[n_base_err + 40:])

            def _take(n_fix, n_int, total):
                picked = []
                for _ in range(n_fix):
                    t = next(fix_pool)
                    oof_df.loc[t, "pf"] = 0  # gain = +1
                    picked.append(t)
                for _ in range(n_int):
                    t = next(int_pool)
                    oof_df.loc[t, "pf"] = 1  # gain = -1
                    picked.append(t)
                while len(picked) < total:
                    picked.append(next(zero_pool))
                return picked

            only_n = 35 - cfg_f["both_n"]
            both_t = _take(cfg_f["both_fix"], cfg_f["both_int"], cfg_f["both_n"])
            only_roi_t = _take(cfg_f["roi_fix"], cfg_f["roi_int"], only_n)
            only_conf_t = _take(cfg_f["conf_fix"], cfg_f["conf_int"], only_n)
            # Give margin and g0 their own tracks from remaining pools? No, they can share fix_pool/zero_pool,
            # wait: fix_pool already yielded tracks with pf=0 (gain=+1)! If margin needs m_fix tracks, let's set
            # margin and g0 scores separately using disjoint or fresh gain tracks? Even simpler:
            # Let's give margin its own score on tracks we put into a separate slice, OR put gain=+1 on 60 tracks first
            # and pick subsets! Wait: both_t + only_roi_t + only_conf_t use at most 16 fixes and 2 intros.
            # Remaining fix_pool still has 84 tracks! Let's mark next 20 of fix_pool as gain=+1 for margin/g0:
            margin_fix_t = [next(fix_pool) for _ in range(cfg_f["m_fix"])]
            for t in margin_fix_t:
                oof_df.loc[t, "pf"] = 0
            margin_t = margin_fix_t + [next(zero_pool) for _ in range(35 - cfg_f["m_fix"])]

            g0_t = margin_fix_t[:cfg_f["g0_fix"]] + [next(zero_pool) for _ in range(35 - cfg_f["g0_fix"])]

            for r in PROPOSAL_ALL_ROUTERS:
                oof_df.loc[idxs, f"score_{r}"] = -100.0
            oof_df.loc[both_t + only_roi_t, "score_g1_roi"] = 10.0
            oof_df.loc[both_t + only_conf_t, "score_confidence"] = 10.0
            oof_df.loc[margin_t, "score_margin"] = 10.0
            oof_df.loc[g0_t, "score_g0"] = 10.0

        fixed_clean_10 = evaluate_proposal_fixed_budget(
            oof_df, budgets=(0.10,), router_keys=PROPOSAL_ALL_ROUTERS, group_col="fold"
        )
        clean_sens_df = evaluate_proposal_fixed_budget(
            oof_df,
            budgets=(0.05, 0.10, 0.25),
            router_keys=("confidence", "margin", "max_logit_norm", "g0", "g1_roi", "ridge_crop", "ridge_roi_only"),
            group_col="fold",
        )

        # 1. Check build_rq1_fold_contrasts
        fc_df = build_rq1_fold_contrasts(fixed_clean_10, budget=0.10, condition="clean_clean", group_col="fold")
        self.assertEqual(fc_df["fold"].tolist(), ["0", "1", "2", "pooled"])
        self.assertEqual(fc_df["k"].tolist(), [35, 35, 35, 105])
        self.assertEqual(fc_df["n_tracks"].tolist(), [349, 349, 348, 1046])
        pooled_fc = fc_df[fc_df["fold"] == "pooled"].iloc[0]
        self.assertEqual(pooled_fc["margin_net_gain"], 46)
        self.assertEqual(pooled_fc["confidence_net_gain"], 34)
        self.assertEqual(pooled_fc["g0_net_gain"], 37)
        self.assertEqual(pooled_fc["g1_roi_net_gain"], 34)
        self.assertEqual(pooled_fc["roi_minus_margin_net_gain"], -12)
        self.assertEqual(pooled_fc["roi_minus_g0_net_gain"], -3)
        # Verify track-weighted pooled accuracy differs from unweighted mean of fold accuracies.
        unweighted_mean_acc = float(fc_df[fc_df["fold"] != "pooled"]["g1_roi_acc_pct"].mean())
        self.assertNotAlmostEqual(float(pooled_fc["g1_roi_acc_pct"]), unweighted_mean_acc, places=4)
        expected_weighted_acc = 100.0 * ((349 - 100 + 12) + (349 - 100 + 13) + (348 - 140 + 9)) / 1046.0
        self.assertAlmostEqual(float(pooled_fc["g1_roi_acc_pct"]), expected_weighted_acc, places=9)

        # 2. Check build_router_pair_overlap_table
        pair = compare_router_pair_fixed_budget(
            oof_df, router_a="g1_roi", router_b="confidence", budget=0.10, condition="clean_clean", group_col="fold"
        )
        ov_df = build_router_pair_overlap_table(pair, group_col="fold")
        self.assertEqual(ov_df["fold"].tolist(), ["0", "1", "2", "pooled"])
        self.assertEqual(ov_df["both_selected"].tolist(), [25, 30, 30, 85])
        self.assertEqual(ov_df["only_a_selected"].tolist(), [10, 5, 5, 20])
        self.assertEqual(ov_df["only_b_selected"].tolist(), [10, 5, 5, 20])
        pooled_ov = ov_df[ov_df["fold"] == "pooled"].iloc[0]
        self.assertEqual(int(pooled_ov["only_a_fixed"]) - int(pooled_ov["only_b_fixed"]), 1)
        self.assertEqual(int(pooled_ov["only_a_introduced"]) - int(pooled_ov["only_b_introduced"]), 1)
        self.assertEqual(int(pooled_ov["net_gain_diff"]), 0)

        # 3. Check build_budget_sensitivity_contrasts
        sens_c_df = build_budget_sensitivity_contrasts(clean_sens_df, budgets=(0.05, 0.10, 0.25))
        self.assertEqual(sens_c_df["budget_pct"].tolist(), [5, 10, 25])
        self.assertEqual(sens_c_df["role"].tolist(), ["sensitivity", "primary_locked", "sensitivity"])

        # 4. Check all 3 modes of run_posthoc_rq1_analysis + standalone Cell 6 execution
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "run_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            oof_df.to_parquet(out_dir / "oof_tracks.parquet", index=False)
            fixed_clean_10.to_csv(out_dir / "rq1_clean_by_fold.csv", index=False)
            clean_sens_df.to_csv(out_dir / "appendix_sensitivity_budgets.csv", index=False)

            res_mem = run_posthoc_rq1_analysis(
                fixed_clean_df=fixed_clean_10, oof_df=oof_df, sens_df=clean_sens_df, save_outputs=False
            )
            res_disk = run_posthoc_rq1_analysis(out_dir=out_dir, save_outputs=True)

            # Parquet-only fallback (delete CSVs)
            (out_dir / "rq1_clean_by_fold.csv").unlink()
            (out_dir / "appendix_sensitivity_budgets.csv").unlink()
            res_pq = run_posthoc_rq1_analysis(out_dir=out_dir, save_outputs=False)

            self.assertEqual(res_mem["sources"]["oof_df"], "in_memory")
            self.assertTrue(res_disk["sources"]["fixed_clean_df"].endswith("rq1_clean_by_fold.csv"))
            self.assertEqual(res_pq["sources"]["fixed_clean_df"], "reconstructed_from_oof_parquet")
            self.assertEqual(res_pq["sources"]["sens_df"], "reconstructed_from_oof_parquet")

            for key in ("fold_contrasts_df", "roi_vs_conf_overlap_df", "budget_sens_contrasts_df"):
                pd.testing.assert_frame_equal(res_mem[key], res_disk[key])
                pd.testing.assert_frame_equal(res_mem[key], res_pq[key])

            # Standalone Cell 6 execution in fresh namespace (without ctx or s3)
            nb_path = Path(__file__).resolve().parents[1] / "notebooks/run_voi_defer.ipynb"
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            cell6 = [c for c in nb["cells"] if c["cell_type"] == "code"][-1]
            with patch.dict("os.environ", {"VOI_PROPOSAL_OUT": str(out_dir)}):
                ns = {"__name__": "__main__"}
                exec("".join(cell6["source"]), ns)
            self.assertIn("posthoc_rq1", ns)
            self.assertTrue(ns["posthoc_rq1"]["checks"]["all_invariants_passed"])
            for csv_name in (
                "rq1_fold_contrasts.csv",
                "rq1_roi_vs_confidence_overlap.csv",
                "rq1_table5_overlap_display.csv",
                "rq1_budget_sensitivity_contrasts.csv",
            ):
                self.assertTrue((out_dir / csv_name).is_file())

    def test_revision1_seed_separation_locked_manifest_and_seed17_reuse(self):
        from voi.backbone import fold_checkpoint_meta, prepare_fold_model
        from voi.data import load_and_verify_locked_proposal_manifest, scan_tracks_pre_dedup
        from voi.proposal_pipeline import (
            create_synthetic_proposal_dataset,
            make_proposal_config,
            stage0_setup_and_provenance,
            stage1_inventory_pilot_and_lock,
            stage2_pilot_replay_and_train_folds,
            verify_seed17_regression,
        )

        cfg_path = Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            synth = create_synthetic_proposal_dataset(root, n_classes=4, tracks_per_class=12, seed=17)

            # 1) Changing train_seeds MUST keep manifest & all 5 fold roles bit-identical when split_seed=17.
            ctx_a = stage0_setup_and_provenance(
                run_mode="smoke_test", data_path=root, out_dir=Path(d) / "run_a",
                config_path=cfg_path, smoke_data_mode="dataset",
                pilot_manifest_path=synth["pilot_manifest_path"], train_seeds=[17], device_str="cpu",
            )
            s1_a = stage1_inventory_pilot_and_lock(ctx_a)

            ctx_b = stage0_setup_and_provenance(
                run_mode="smoke_test", data_path=root, out_dir=Path(d) / "run_b",
                config_path=cfg_path, smoke_data_mode="dataset",
                pilot_manifest_path=synth["pilot_manifest_path"], train_seeds=[29, 42, 53], device_str="cpu",
            )
            s1_b = stage1_inventory_pilot_and_lock(ctx_b)
            pd.testing.assert_frame_equal(s1_a["manifest_df"], s1_b["manifest_df"])

            # 2) Locked manifest preserves all 5 roles and rejects tampered roles.
            locked_path = Path(d) / "run_a/manifest.csv"
            pre_df, pre_excl, _ = scan_tracks_pre_dedup(root, ctx_a["cfg"])
            pool_lock, _, _, lock_sum = load_and_verify_locked_proposal_manifest(
                locked_path, pre_df, s1_a["pilot_info"], ctx_a["cfg"], exclusions_df=pre_excl
            )
            self.assertEqual(lock_sum["manifest_source"], "locked_external_manifest")
            pd.testing.assert_frame_equal(
                pool_lock[s1_a["manifest_df"].columns], s1_a["manifest_df"]
            )

            tampered = s1_a["manifest_df"].copy()
            non_test_idx = tampered.index[tampered["fold_0_role"] != "test"][0]
            tampered.loc[non_test_idx, "fold_0_role"] = "test"
            tampered_path = Path(d) / "tampered_manifest.csv"
            tampered.to_csv(tampered_path, index=False)
            with self.assertRaisesRegex(ValueError, "disagrees with outer_fold"):
                load_and_verify_locked_proposal_manifest(
                    tampered_path, pre_df, s1_a["pilot_info"], ctx_a["cfg"], exclusions_df=pre_excl
                )

            # 3) Seed-17 checkpoint reuse succeeds with different code_sha/config_sha when compat meta matches,
            #    and strictly rejects mismatched train_ids_sha / fold / seed.
            man_a = s1_a["manifest_df"]
            tr_fit = man_a[man_a["fold_0_role"] == "backbone_train"].reset_index(drop=True)
            tr_val = man_a[man_a["fold_0_role"] == "backbone_val"].reset_index(drop=True)
            cfg_reuse = make_proposal_config("smoke_test", cfg_path)
            meta_orig = fold_checkpoint_meta(
                cfg_reuse, fold_id=0, seed=17, train_ids=tr_fit["track_id"].tolist(),
                val_ids=tr_val["track_id"].tolist(), code_sha="old_code", config_sha="old_cfg", data_sha=ctx_a["data_sha"],
            )
            ext_dir = Path(d) / "ext_fold0"
            _, ext_sha, ext_ckpt, _ = prepare_fold_model(
                root, tr_fit, tr_val, cfg_reuse, 0, 17, meta_orig, torch.device("cpu"), ext_dir, lambda *_: None
            )
            meta_new_code = fold_checkpoint_meta(
                cfg_reuse, fold_id=0, seed=17, train_ids=tr_fit["track_id"].tolist(),
                val_ids=tr_val["track_id"].tolist(), code_sha="new_code", config_sha="new_cfg", data_sha=ctx_a["data_sha"],
            )
            reused_dir = Path(d) / "reused_fold0"
            _, _, _, stats_reused = prepare_fold_model(
                root, tr_fit, tr_val, cfg_reuse, 0, 17, meta_new_code, torch.device("cpu"), reused_dir, lambda *_: None,
                external_checkpoint_path=ext_ckpt, external_expected_sha=ext_sha,
            )
            self.assertTrue(stats_reused["reused_from_checkpoint"])

            meta_bad_seed = fold_checkpoint_meta(
                cfg_reuse, fold_id=0, seed=29, train_ids=tr_fit["track_id"].tolist(),
                val_ids=tr_val["track_id"].tolist(), code_sha="new_code", config_sha="new_cfg", data_sha=ctx_a["data_sha"],
            )
            with self.assertRaisesRegex(ValueError, "Incompatible external fold checkpoint"):
                prepare_fold_model(
                    root, tr_fit, tr_val, cfg_reuse, 0, 29, meta_bad_seed, torch.device("cpu"),
                    Path(d) / "bad_reused", lambda *_: None, external_checkpoint_path=ext_ckpt,
                )

            # 4) Seed-17 regression check passes on exact 1046/105/-7/+2/83/22 numbers and halts Stage 2 on mismatch.
            reg_dir = Path(d) / "reg_check"
            synth_rows = []
            for f_id, n_f in [(0, 349), (1, 349), (2, 348)]:
                f_dir = reg_dir / "folds" / "seed_17" / f"fold_{f_id}"
                f_dir.mkdir(parents=True, exist_ok=True)
                rows_f = []
                for idx in range(n_f):
                    y = 0
                    p0 = 1 if idx < 80 else 0
                    pf = 0 if idx < 50 else p0
                    sc_conf = 10.0 if idx < 35 else -1.0
                    # Make g1_roi share 83/105 with confidence: (27, 28, 28) both -> 83 both, 22 exclusive!
                    n_both = 27 if f_id == 0 else 28
                    if idx < n_both or (35 <= idx < 35 + (35 - n_both)):
                        sc_roi = 10.0
                    else:
                        sc_roi = -1.0
                    # Give g1_roi exact +2 over g0 and -7 vs margin across pooled folds:
                    # f_id==0: both=27 (all pf=0 -> +27), only_roi=8 (2 pf=0, rest 0 -> +2) -> roi=+29;
                    # Set g0=+28, margin=+31 on fold 0; f1: roi=+28, g0=+27, margin=+31; f2: roi=+28, g0=+28, margin=+30.
                    # Wait: simpler - set scores directly with deterministic gain tracks!
                    rows_f.append({
                        "fold": f_id, "seed": 17, "condition": "clean_clean",
                        "track_id": f"f{f_id}_{idx:04d}", "tie_break_key": f"tb_{f_id}_{idx:04d}",
                        "class_id": y, "p0": p0, "pf": pf,
                        "score_confidence": sc_conf, "score_g1_roi": sc_roi,
                        "score_g0": -1.0, "score_margin": -1.0,
                        "score_max_logit_norm": -1.0, "score_ridge_roi_only": -1.0,
                        "score_ridge_crop": -1.0, "score_g1_roi_interact": -1.0,
                        "score_ridge_crop_interact": -1.0, "score_ridge_no_p": -1.0,
                        "score_ridge_no_m": -1.0, "score_ridge_no_h": -1.0,
                    })
                df_f = pd.DataFrame(rows_f)
                # Explicit gains so: roi=65 (83 both with conf, 22 excl), g0=63 (+2), margin=72 (-7).
                # On fold 0: both_t=0..26 (20 fix), only_roi_t=35..42 (2 fix) -> roi=22; g0 picks 0..19 + 43..57 -> 20; margin picks 0..24 + 43..52 -> 25.
                # Fold 1/2: both_t=0..27 (20 fix), only_roi_t=35..41 (1 fix) -> roi=21; g0 picks 0..20 + 43..56 -> 21; margin picks 0..23 + 43..53 -> 24.
                #Wait: fold0 roi=22, g0=20 (+2); fold1 roi=21, g0=21 (0); fold2 roi=21, g0=21 (0) -> total roi-g0=+2!
                # Margin: fold0=25 (-3), fold1=23 (-2), fold2=23 (-2) -> total roi-margin=-7!
                df_f["pf"] = df_f["p0"]
                n_both = 27 if f_id == 0 else 28
                fix_idxs = list(range(20)) + list(range(35, 37 if f_id == 0 else 36)) + list(range(43, 55))
                df_f.loc[fix_idxs, "pf"] = 0
                df_f.loc[:, "score_confidence"] = -1.0
                df_f.loc[list(range(35)), "score_confidence"] = 10.0
                df_f.loc[:, "score_g1_roi"] = -1.0
                df_f.loc[list(range(n_both)) + list(range(35, 35 + (35 - n_both))), "score_g1_roi"] = 10.0
                df_f.loc[:, "score_g0"] = -1.0
                g0_fix_n = 20 if f_id == 0 else 21
                g0_picks = list(range(20)) + ([43] if f_id > 0 else []) + list(range(60, 60 + (35 - g0_fix_n)))
                df_f.loc[g0_picks, "score_g0"] = 10.0
                df_f.loc[:, "score_margin"] = -1.0
                m_fix_n = (25 if f_id == 0 else 23)
                m_picks = list(range(20)) + list(range(43, 43 + (m_fix_n - 20))) + list(range(60, 60 + (35 - m_fix_n)))
                df_f.loc[m_picks, "score_margin"] = 10.0
                df_f.to_parquet(f_dir / "oof_tracks.parquet", index=False)

            reg = verify_seed17_regression(reg_dir, primary_seed=17, budget=0.10, outer_folds=3)
            self.assertTrue(reg["matches_reference"], f"Expected regression match, got {reg}")

            # Enforce gate in Stage 2: synthetic data has N=84 != 1046, so enforce_seed17_regression=True MUST raise.
            ctx_enf = stage0_setup_and_provenance(
                run_mode="smoke_test", data_path=root, out_dir=Path(d) / "run_enforce",
                config_path=cfg_path, smoke_data_mode="dataset",
                pilot_manifest_path=synth["pilot_manifest_path"], train_seeds=[17, 29],
                enforce_seed17_regression=True, device_str="cpu",
            )
            s1_enf = stage1_inventory_pilot_and_lock(ctx_enf)
            with self.assertRaisesRegex(RuntimeError, "Seed-17 regression check failed"):
                stage2_pilot_replay_and_train_folds(ctx_enf, s1_enf)
            self.assertFalse((Path(d) / "run_enforce/folds/seed_29").exists())

    def test_revision2_roi_size_stratification_and_interaction_routers(self):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from voi.data import anonymous_tie_key
        from voi.fixed_budget import evaluate_roi_size_stratification, verify_proposal_invariants
        from voi.proposal_pipeline import make_proposal_config
        from voi.routers import (
            PROPOSAL_ALL_ROUTERS,
            ProposalRouterBundle,
            compute_fusion_targets,
            extract_frame0_features,
            fit_proposal_routers,
            fit_ridge_with_interaction,
        )

        cfg = make_proposal_config("smoke_test", Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml")
        rng = np.random.default_rng(314)
        n_fit, n_cal, n_test = 60, 40, 90
        n_tot = n_fit + n_cal + n_test
        z0 = rng.normal(size=(n_tot, 43)).astype(np.float32)
        z15 = rng.normal(size=(n_tot, 43)).astype(np.float32)
        y = np.arange(n_tot) % 43
        roi = rng.uniform(3.0, 8.0, size=n_tot)
        crop = roi + rng.normal(scale=0.15, size=n_tot)
        tids = [f"00000_{i:05d}" for i in range(n_tot)]
        t_keys = [anonymous_tie_key(t, 202604) for t in tids]
        feat = extract_frame0_features(z0, log_roi_area=roi, log_crop_area=crop)
        targ = compute_fusion_targets(z0, z15, y, fusion_mode="mean")
        df_all = pd.concat([
            pd.DataFrame({"track_id": tids, "class_id": y, "tie_break_key": t_keys, "condition": "clean_clean", "fold": 0, "seed": 17}),
            feat,
            targ,
        ], axis=1)
        dev_fit = df_all.iloc[:n_fit].reset_index(drop=True)
        dev_cal = df_all.iloc[n_fit:n_fit + n_cal].reset_index(drop=True)
        test_df = df_all.iloc[n_fit + n_cal:].reset_index(drop=True)

        # 1) Verify fit_ridge_with_interaction matches manual dev_fit-standardized sklearn Ridge to <1e-10.
        cols_roi = ["max_prob", "margin", "norm_entropy", "log_roi_area"]
        x_fit = dev_fit[cols_roi].to_numpy(dtype=np.float64)
        x_tst = test_df[cols_roi].to_numpy(dtype=np.float64)
        y_fit = dev_fit["gain"].to_numpy(dtype=np.float64)
        fast_int = fit_ridge_with_interaction(x_fit, y_fit, alpha=10.0, idx_a=3, idx_b=1)

        m_a, s_a = float(np.mean(x_fit[:, 3])), float(np.std(x_fit[:, 3]))
        m_b, s_b = float(np.mean(x_fit[:, 1])), float(np.std(x_fit[:, 1]))
        x_fit_sk = np.column_stack((x_fit, ((x_fit[:, 3] - m_a) / s_a) * ((x_fit[:, 1] - m_b) / s_b)))
        x_tst_sk = np.column_stack((x_tst, ((x_tst[:, 3] - m_a) / s_a) * ((x_tst[:, 1] - m_b) / s_b)))
        sk_preds = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(x_fit_sk, y_fit).predict(x_tst_sk)
        np.testing.assert_allclose(fast_int.predict(x_tst), sk_preds, rtol=1e-10, atol=1e-10)

        # 2) Verify bundle serialization, score_frame0 / score_single parity, and invariants.
        bundle, alpha_recs = fit_proposal_routers(dev_fit, dev_cal, cfg, fold=0, seed=17)
        restored = ProposalRouterBundle.from_dict(bundle.to_dict())
        sc_orig = bundle.score_frame0(test_df)
        sc_rest = restored.score_frame0(test_df)
        for r_k in ("g1_roi_interact", "ridge_crop_interact"):
            np.testing.assert_allclose(sc_orig[r_k], sc_rest[r_k], rtol=1e-12, atol=1e-12)
            row0 = test_df.iloc[0]
            single_val = restored.score_single(
                r_k,
                [row0["max_prob"], row0["margin"], row0["norm_entropy"]],
                log_roi_area=row0["log_roi_area"],
                log_crop_area=row0["log_crop_area"],
            )
            self.assertAlmostEqual(single_val, float(sc_orig[r_k][0]), places=12)
        for k_name, arr in sc_orig.items():
            test_df[f"score_{k_name}"] = arr
        inv = verify_proposal_invariants(test_df, router_keys=PROPOSAL_ALL_ROUTERS, budget=0.10, group_col="fold")
        self.assertTrue(inv["all_passed"])

        # 3) Verify tertile thresholds come strictly from dev_fit and strata sum to whole-fold top-k.
        by_seed_df, sum_df, thresh_df = evaluate_roi_size_stratification(
            dev_fit, test_df, budget=0.10, condition="clean_clean",
            routers=("g0", "g1_roi", "g1_roi_interact", "ridge_crop_interact"),
            size_col="log_roi_area", group_col="fold",
        )
        expected_q33, expected_q67 = np.quantile(dev_fit["log_roi_area"].to_numpy(), [1.0 / 3.0, 2.0 / 3.0])
        self.assertAlmostEqual(float(thresh_df.iloc[0]["q33_log"]), float(expected_q33), places=12)
        self.assertAlmostEqual(float(thresh_df.iloc[0]["q67_log"]), float(expected_q67), places=12)
        roi_rows = by_seed_df[by_seed_df["router"] == "g1_roi"]
        self.assertEqual(int(roi_rows["n_tracks"].sum()), len(test_df))
        self.assertEqual(int(roi_rows["n_selected"].sum()), 9)
        self.assertEqual(int(roi_rows["delta_selected_vs_g0"].sum()), 0)
        self.assertTrue((sum_df["analysis_role"] == "exploratory_post_review").all())

    def test_revision3_f0_f15_horizon_table_and_early_exit_curve(self):
        from voi.data import anonymous_tie_key
        from voi.report import build_early_exit_tradeoff_curve, build_rq3_horizon_tradeoff_table
        from voi.routers import PROPOSAL_ALL_ROUTERS

        rq3_summary = pd.DataFrame([
            {"condition": "clean_clean", "policy": "frame0", "router": "frame0", "label": "F0 only", "n_tracks": 1046, "pct_exit_f0": 100.0, "timely_acc_m0_pct": 75.43, "timely_acc_m15_pct": 75.43, "cnn_passes_per_track": 1.0, "mean_ms": 1.1, "p95_ms": 1.4},
            {"condition": "clean_clean", "policy": "g1_roi__mean", "router": "g1_roi", "label": "Ridge + ROI", "n_tracks": 1046, "pct_exit_f0": 90.92, "timely_acc_m0_pct": 71.89, "timely_acc_m15_pct": 77.82, "cnn_passes_per_track": 1.091, "mean_ms": 1.3, "p95_ms": 2.2},
            {"condition": "clean_clean", "policy": "margin__mean", "router": "margin", "label": "Margin", "n_tracks": 1046, "pct_exit_f0": 89.87, "timely_acc_m0_pct": 71.51, "timely_acc_m15_pct": 78.68, "cnn_passes_per_track": 1.101, "mean_ms": 1.3, "p95_ms": 2.2},
            {"condition": "clean_clean", "policy": "frame15", "router": "frame15", "label": "F15 only", "n_tracks": 1046, "pct_exit_f0": 0.0, "timely_acc_m0_pct": 0.0, "timely_acc_m15_pct": 86.23, "cnn_passes_per_track": 1.0, "mean_ms": 1.1, "p95_ms": 1.4},
            {"condition": "clean_clean", "policy": "always_both__mean", "router": "always_both", "label": "Always Both", "n_tracks": 1046, "pct_exit_f0": 0.0, "timely_acc_m0_pct": 0.0, "timely_acc_m15_pct": 85.0, "cnn_passes_per_track": 2.0, "mean_ms": 2.2, "p95_ms": 2.6},
        ])
        hz_df = build_rq3_horizon_tradeoff_table(rq3_summary, condition="clean_clean")
        self.assertEqual(hz_df["Chính sách"].tolist()[:4], ["F0-only", "Ridge + ROI (g1_roi)", "Margin", "F15-only"])
        self.assertAlmostEqual(float(hz_df[hz_df["router"] == "frame15"]["Trả lời được tại F0 (%)"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(hz_df[hz_df["router"] == "frame15"]["Lượt CNN/biển"].iloc[0]), 1.0)
        self.assertAlmostEqual(float(hz_df[hz_df["router"] == "frame0"]["Trả lời được tại F0 (%)"].iloc[0]), 100.0)

        # Early-exit curve calibrated on dev_cal and evaluated on test.
        rng = np.random.default_rng(7)
        rows_cal, rows_oof = [], []
        for s_val in (17, 29):
            for f_id in (0, 1, 2):
                for kind, dst, n_rows in [("cal", rows_cal, 20), ("test", rows_oof, 30)]:
                    for i in range(n_rows):
                        tid = f"{kind}_{f_id}_{i:03d}"
                        y = 0
                        p0 = 0 if i < 20 else 1
                        p15 = 0
                        pf = 0 if i < 26 else 1
                        dst.append({
                            "seed": s_val, "fold": f_id, "condition": "clean_clean",
                            "track_id": tid, "tie_break_key": anonymous_tie_key(tid, 202604),
                            "class_id": y, "p0": p0, "p15": p15, "pf": pf,
                            "max_prob": 0.9 - 0.02 * i, "margin": 0.8 - 0.02 * i, "norm_entropy": 0.1 + 0.02 * i,
                            "log_roi_area": 5.0, "log_crop_area": 5.5,
                            "score_confidence": -(0.9 - 0.02 * i),
                            "score_margin": -(0.8 - 0.02 * i),
                            "score_g0": float(rng.normal() + (0.5 if i >= 20 else -0.5)),
                            "score_g1_roi": float(rng.normal() + (0.6 if i >= 20 else -0.6)),
                        })
        cal_df = pd.DataFrame(rows_cal)
        oof_df = pd.DataFrame(rows_oof)
        cfg = {"defer_budget": 0.10, "proposal": {"defer_budget": 0.10, "early_exit_curve_budgets": [0.0, 0.10, 0.50, 1.0]}}
        curve = build_early_exit_tradeoff_curve(cal_df, oof_df, cfg, routers=("g1_roi", "margin"))
        f0_ref = curve[curve["router"] == "frame0"].iloc[0]
        ab_ref = curve[curve["router"] == "always_both"].iloc[0]
        roi_0 = curve[(curve["router"] == "g1_roi") & np.isclose(curve["cal_budget"], 0.0)].iloc[0]
        roi_1 = curve[(curve["router"] == "g1_roi") & np.isclose(curve["cal_budget"], 1.0)].iloc[0]
        self.assertAlmostEqual(float(roi_0["pct_exit_f0"]), 100.0)
        self.assertAlmostEqual(float(roi_0["timely_acc_m15_pct"]), float(f0_ref["timely_acc_m15_pct"]))
        self.assertAlmostEqual(float(roi_1["pct_exit_f0"]), 0.0)
        self.assertAlmostEqual(float(roi_1["timely_acc_m15_pct"]), float(ab_ref["timely_acc_m15_pct"]))

    def test_revision4_multiseed_shared_bootstrap_power_pilot_audit_and_table5(self):
        from voi.data import compare_pilot_ids_with_legacy_seed
        from voi.fixed_budget import build_router_pair_overlap_table, compare_router_pair_fixed_budget, format_table5_overlap_display
        from voi.proposal_pipeline import make_proposal_config, stage0_setup_and_provenance, stage1_inventory_pilot_and_lock
        from voi.report import compute_paired_disagreement_power, paired_multiseed_oof_bootstrap

        # 1) Multi-seed shared-track bootstrap: exact same N tracks across seeds (never S*N),
        #    separated ROI-Margin (primary) vs ROI-g0 (secondary).
        rows = []
        for s_val in (17, 29, 42):
            for f_id, n_f in [(0, 20), (1, 20), (2, 20)]:
                for i in range(n_f):
                    y = 0
                    p0 = 1 if i < 8 else 0
                    pf = 0 if i < 6 else p0
                    rows.append({
                        "seed": s_val, "fold": f_id, "condition": "clean_clean",
                        "track_id": f"f{f_id}_{i:03d}", "tie_break_key": f"{f_id}_{i:03d}",
                        "class_id": y, "p0": p0, "pf": pf,
                        "max_prob": 0.5, "margin": 0.1 if i < 2 else 0.9, "norm_entropy": 0.5,
                        "score_margin": 10.0 if i < 2 else -1.0,
                        "score_g0": 10.0 if i in (0, 6) else -1.0,
                        "score_g1_roi": 10.0 if (i in (0, 1) if s_val != 29 else i in (0, 2)) else -1.0,
                        "score_confidence": 10.0 if i in (0, 7) else -1.0,
                    })
        oof_ms = pd.DataFrame(rows)
        ms_boot = paired_multiseed_oof_bootstrap(
            oof_ms,
            contrasts=[
                ("g1_roi", "margin", "ROI - Margin", "primary"),
                ("g1_roi", "g0", "ROI - g0", "secondary_clean"),
            ],
            condition="clean_clean", budget=0.10, n_bootstrap=80, bootstrap_seed=17,
        )
        self.assertEqual(int(ms_boot["n_unique_tracks"].iloc[0]), 60)
        self.assertEqual(int(ms_boot["n_seeds"].iloc[0]), 3)
        h1 = ms_boot[ms_boot["comparison"] == "g1_roi_vs_margin"].iloc[0]
        g0_cmp = ms_boot[ms_boot["comparison"] == "g1_roi_vs_g0"].iloc[0]
        self.assertAlmostEqual(float(h1["mean_net_diff"]), 0.0)
        self.assertGreater(float(g0_cmp["mean_net_diff"]), 0.0)
        self.assertTrue(np.isnan(h1["p_holm"]))

        # 2) Paired-disagreement power separates selection disagreement from correctness disagreement.
        pw_df = compute_paired_disagreement_power(oof_ms, n_sim=200, sim_seed=17)
        self.assertEqual(len(pw_df), 2)
        pw_g0 = pw_df[pw_df["comparison"] == "g1_roi_vs_g0"].iloc[0]
        self.assertGreater(float(pw_g0["mean_n_disagree_correctness"]), 0.0)
        self.assertGreater(int(pw_g0["sim_n_for_target_power"]), 0)
        self.assertIn("not selection overlap", pw_g0["assumptions"])

        # 3) Table 5 display labels & invariant both + exclusive == k.
        oof_17 = oof_ms[oof_ms["seed"] == 17]
        pair = compare_router_pair_fixed_budget(oof_17, "g1_roi", "confidence", budget=0.10, condition="clean_clean")
        ov = build_router_pair_overlap_table(pair, group_col="fold")
        disp = format_table5_overlap_display(ov, group_col="fold")
        self.assertIn("Cả hai chọn", disp.columns)
        self.assertIn("Chỉ một bên chọn (mỗi bên)", disp.columns)
        self.assertTrue(((disp["Cả hai chọn"] + disp["Chỉ một bên chọn (mỗi bên)"]) == disp["Tổng quota (k)"]).all())

        # 4) Pilot audit: reconstructed_from_legacy_seed status + historical diff check.
        cfg_path = Path(__file__).resolve().parents[1] / "configs/gtsrb.yaml"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            _write_synthetic_gtsrb(root, classes=(0, 1, 2), tracks_per_class=10, size=16)
            ctx = stage0_setup_and_provenance(
                run_mode="full", data_path=root, out_dir=Path(d) / "out",
                config_path=cfg_path, reconstruct_pilot_from_legacy_seed=True, device_str="cpu",
            )
            ctx["cfg"]["proposal"]["expected_pilot_count"] = 6
            s1 = stage1_inventory_pilot_and_lock(ctx)
            audit = json.loads((Path(d) / "out/pilot_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["pilot_status"], "reconstructed_from_legacy_seed")
            self.assertEqual(audit["pool_pilot_track_intersection"], 0)
            self.assertEqual(audit["pool_pilot_pixel_hash_intersection"], 0)
            self.assertTrue(audit["exact_match_with_legacy_seed"])

            # Perturbed historical pilot list triggers exact diff detection.
            fake_pilot = dict(s1["pilot_info"])
            fake_pilot["source"] = "historical_manifest"
            fake_pilot["status"] = "verified_historical_manifest"
            fake_pilot["pilot_ids"] = [*s1["pilot_info"]["pilot_ids"][1:], "00000_00009"]
            diff_df, cmp_stats = compare_pilot_ids_with_legacy_seed(root, make_proposal_config("full", cfg_path), fake_pilot)
            self.assertFalse(cmp_stats["exact_match_with_legacy_seed"])
            self.assertEqual(len(diff_df), 2)


if __name__ == "__main__":
    unittest.main()
