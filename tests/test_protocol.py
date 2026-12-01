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
from voi.data import manifest, quality, read_image
from voi.policies import Rule, budget_rule, calibrate, oracle_under_cost_budget
from voi.report import _ci_verdict, holm_bonferroni, paired, reports
from voi.routers import (
    CHEAP, PAID, Routers, _fit_mlp_u, _interact_xq_features, _poly2_features,
    cheap, fit, ridge, ridge_gate, ridge_interact, select_hyperparams,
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
                "track_results.parquet", "rq1.csv", "rq1_sensitivity.csv", "rq2.csv",
                "rq2_sensitivity.csv", "accuracy_latency.png", "summary.md",
            ):
                self.assertTrue((out / fname).is_file(), f"Missing output: {fname}")
            proto = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
            self.assertIn("17", proto["seeds"])
            self.assertIn("latency_cal", proto["seeds"]["17"])

            # Verify frame15 single-frame cost, CPU gpu_hours == 0, and exact resume idempotency.
            tracks = pd.read_parquet(out / "track_results.parquet")
            f15 = tracks[tracks.policy.eq("frame15")]
            self.assertTrue(np.allclose(f15["cost_ms_est"].to_numpy(), 0.0))
            rq2 = pd.read_csv(out / "rq2.csv")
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


if __name__ == "__main__":
    unittest.main()
