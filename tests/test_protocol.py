import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from voi.benchmark import Online, TrackPaths
from voi.data import manifest, quality, read_image
from voi.policies import Rule, budget_rule, calibrate
from voi.report import paired
from voi.routers import Routers


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


class ProtocolTest(unittest.TestCase):
    def test_window_single_and_ties(self):
        window = Rule("window", cutoff=-.25, center=.5, tie_id="b")
        single = Rule("single", cutoff=-.5, tie_id="b")
        for confidence, track, expect in [(.125, "a", False), (.25, "b", True),
                                          (.5, "z", True), (.75, "a", True),
                                          (.75, "c", False), (.875, "a", False)]:
            self.assertEqual(window.buy(np.array([[1 - confidence]]), track, None), expect)
        for conf, track, expect in [(.25, "z", True), (.5, "b", True), (.5, "c", False), (.75, "a", False)]:
            self.assertEqual(single.buy(np.array([[1 - conf]]), track, None), expect)
        rule = budget_rule("gate", [2, 1, 1], ["a", "b", "b"], 2)
        self.assertEqual((rule.cutoff, rule.tie_id), (2, "a"))

    def test_oracle_uses_only_profitable_switches_under_cap(self):
        dev = pd.DataFrame(dict(track_id=list("abcd"), u=[.5] * 4, gate=[2., 1., 0., 0.],
                                mlp=[0.] * 4, v=[1., 1., -1., 0.], gain=[1, 1, -1, 0],
                                d0=[False] * 4, d1=[True] * 4))
        _, oracle = calibrate(dev, {"acquire_budget": .25}, 0)
        self.assertEqual(oracle["oracle_accuracy_gain_pp"], 25.)
        self.assertEqual(oracle["dev_acquisitions"], 1)

    def test_online_reads_only_purchased_inputs(self):
        cfg = dict(image_size=16, normalize_mean=[0] * 3, normalize_std=[1] * 3)
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            Image.new("RGB", (16, 16), (10, 0, 0)).save(path / "a.png")
            Image.new("RGB", (16, 16), (0, 255, 0)).save(path / "b.png")
            online = Online(path, model, torch.device("cpu"), cfg)
            for buy in (False, True):
                for defer in (False, True):
                    paths = TrackPaths("a", "a.png", "b.png" if defer else "must-never-open.png")
                    m = Constant(float(defer))
                    routers = Routers(m, m, Constant(float(buy)), m, .5)
                    with patch("voi.benchmark.quality", wraps=quality) as feature, patch.object(
                            online, "read", wraps=online.read) as read:
                        r = online.track(paths, ("clean", "clean"), Rule("gate", cutoff=.5), routers)
                    self.assertEqual(feature.call_count, buy)
                    self.assertEqual(read.call_count, 1 + defer)
                    self.assertEqual((r["n_read15"], r["n_quality"], r["prediction"]),
                                     (int(defer), int(buy), int(defer)))

    def test_manifest_and_corruptions(self):
        cfg = dict(dev_fraction=.2, eval_fraction=.2, split_seed=1, image_size=16,
                   gaussian_radius=1.6, motion_width=5)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "Train/0").mkdir(parents=True)
            rows = []
            for i in range(5):
                for frame in [0, 15]:
                    name = f"Train/0/00000_{i:05}_{frame:05}.png"
                    pixels = np.zeros((16, 16, 3), dtype=np.uint8)
                    pixels[:, 8, :] = 255
                    Image.fromarray(pixels).save(root / name)
                    rows.append((0, name))
            df = pd.DataFrame(rows, columns=["ClassId", "Path"])
            df.to_csv(root / "Train.csv", index=False)
            m = manifest(root, cfg)
            self.assertEqual(len(m), 5)
            m = m.iloc[::-1].reset_index(drop=True)
            m.to_csv(root / "old.csv", index=False)
            pd.testing.assert_frame_equal(m, manifest(root, cfg, root / "old.csv"))
            for mode in ("gaussian", "motion"):
                self.assertFalse(np.array_equal(read_image(root / name, mode, cfg), pixels))
            df.iloc[:-1].to_csv(root / "Train.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Incomplete pair"):
                manifest(root, cfg)

    def test_paired_ci_and_sign_sensitivity(self):
        mean, _, _, sensitive = paired([0, 0, 1], np.random.default_rng(17), 100)
        self.assertAlmostEqual(mean, 1/3)
        self.assertTrue(sensitive)


if __name__ == "__main__":
    unittest.main()
