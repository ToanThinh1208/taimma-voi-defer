import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from voi.data import build_proposal_manifest, read_image, roi_crop_correlation
from voi.lisa import (
    create_synthetic_lisa_light_dataset,
    create_synthetic_lisa_sign_dataset,
    scan_lisa_light_tracks_pre_dedup,
    scan_lisa_sign_tracks_pre_dedup,
)
from voi.proposal_pipeline import run_proposal_all
from voi.run import main as run_cli_main

REPO = Path(__file__).resolve().parents[1]


class LisaDatasetTest(unittest.TestCase):
    def test_lisa_sign_csv_parsing_decorrelated_crop_and_bbox_crop(self):
        cfg = yaml.safe_load((REPO / "configs/lisa_sign.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "lisa_sign"
            create_synthetic_lisa_sign_dataset(data_dir, n_classes=4, tracks_per_class=8, seed=17)

            pre_df, excl_df, meta = scan_lisa_sign_tracks_pre_dedup(data_dir, cfg)
            self.assertEqual(meta["dataset"], "lisa_sign")
            self.assertEqual(meta["num_classes"], 4)
            self.assertEqual(len(pre_df), 32)
            # Two signs sharing the same full frame (vid0/shared_f0.png) must both survive.
            shared_rows = pre_df[pre_df["frame0"] == "vid0/shared_f0.png"]
            self.assertEqual(len(shared_rows), 2)
            self.assertNotEqual(
                shared_rows.iloc[0]["frame0_pixel_sha"],
                shared_rows.iloc[1]["frame0_pixel_sha"],
            )

            # Edge cases recorded cleanly in exclusions.
            reasons = set(excl_df["reason"].astype(str))
            self.assertIn("on_another_road", reasons)
            self.assertIn("rare_class_below_min_tracks", reasons)
            self.assertIn("missing_image_file", reasons)

            # Full-frame crop area is constant -> no crop bias (pearson_r is None, log_roi_area varies).
            corr = roi_crop_correlation(pre_df, "lisa_sign_all")
            self.assertIsNone(corr["pearson_r"])
            self.assertGreater(float(pre_df["log_roi_area"].std()), 0.05)

            # Bbox crop reading isolates the sign instead of resizing the full 160x120 scene.
            r0 = shared_rows.iloc[0]
            bbox0 = (r0["f0_x1"], r0["f0_y1"], r0["f0_x2"], r0["f0_y2"])
            cropped_im = read_image(data_dir / r0["frame0"], "clean", cfg, bbox=bbox0)
            full_im = read_image(data_dir / r0["frame0"], "clean", {**cfg, "crop": "full_frame"})
            self.assertEqual(cropped_im.size, (cfg["image_size"], cfg["image_size"]))
            self.assertGreater(float(np.abs(np.asarray(cropped_im, dtype=float) - np.asarray(full_im, dtype=float)).mean()), 1.0)

    def test_lisa_light_csv_parsing_clip_disjoint_and_state_transition(self):
        cfg = yaml.safe_load((REPO / "configs/lisa_light.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "lisa_light"
            create_synthetic_lisa_light_dataset(data_dir, tracks_per_clip_per_class=3, seed=17)

            pre_df, excl_df, meta = scan_lisa_light_tracks_pre_dedup(data_dir, cfg)
            self.assertEqual(meta["dataset"], "lisa_light")
            self.assertEqual(meta["num_classes"], 3)
            # 6 clips * 3 classes * 3 tracks = 54 valid tracks (duplicate CSVs deduped, 1 transition track excluded).
            self.assertEqual(len(pre_df), 54)
            self.assertEqual(set(pre_df["lighting_condition"].unique()), {"day", "night"})
            self.assertIn("state_transition_in_track", set(excl_df["reason"].astype(str)))

            pilot_info = {"pilot_ids": [], "pilot_pixel_hashes": [], "source": "not_applicable_non_gtsrb"}
            pool, _, _, summary = build_proposal_manifest(pre_df, pilot_info, cfg, excl_df, pre_df)
            self.assertEqual(summary["outer_split_group_effective"], "clip")
            self.assertEqual(summary["lighting_counts"], {"day": 27, "night": 27})

            # Strict zero clip leakage across outer folds.
            clip_folds = pool.groupby("origin_file")["outer_fold"].nunique()
            self.assertTrue((clip_folds == 1).all())

    def test_lisa_sign_end_to_end_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "out_lisa_sign"
            res = run_proposal_all(
                data_path=None,
                out_dir=out_dir,
                config_path=REPO / "configs/lisa_sign.yaml",
                run_mode="smoke_test",
                smoke_data_mode="synthetic",
                device_str="cpu",
            )
            self.assertTrue(res["s5"]["complete"])
            self.assertTrue((out_dir / "class_mapping.json").is_file())
            cmap = json.loads((out_dir / "class_mapping.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cmap), 4)
            for fname in (
                "manifest.csv",
                "table1_data_split.csv",
                "table2_clean_accuracy.csv",
                "rq1_multiseed_contrasts.csv",
                "rq1_multiseed_bootstrap_contrasts.csv",
                "rq2_dual_oracle.csv",
                "online_tracks.parquet",
                "table_rq3_f0_f15_tradeoff.csv",
                "proposal_summary.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

            t2 = pd.read_csv(out_dir / "table2_clean_accuracy.csv")
            self.assertIn("g1_roi", set(t2["router"]))
            self.assertIn("ridge_crop", set(t2["router"]))
            self.assertTrue(np.all(np.isfinite(t2["Accuracy (%)"].to_numpy(dtype=float))))

    def test_lisa_light_end_to_end_smoke_cpu_with_day_night(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "out_lisa_light"
            res = run_proposal_all(
                data_path=None,
                out_dir=out_dir,
                config_path=REPO / "configs/lisa_light.yaml",
                run_mode="smoke_test",
                smoke_data_mode="synthetic",
                device_str="cpu",
            )
            self.assertTrue(res["s5"]["complete"])
            for fname in (
                "class_mapping.json",
                "table1_data_split.csv",
                "table2_clean_accuracy.csv",
                "rq1_lighting_subgroup_by_seed.csv",
                "rq1_lighting_subgroup_summary.csv",
                "rq1_day_to_night_shift.csv",
                "rq1_lighting_bootstrap_contrasts.csv",
                "rq2_dual_oracle_by_lighting.csv",
                "rq2_lighting_oracle_comparison.csv",
                "rq3_lighting_online_summary.csv",
                "table_rq3_lighting_tradeoff.csv",
                "figure_lighting_day_vs_night.png",
                "proposal_summary.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing LISA Light output {fname}")

            l_sub = pd.read_csv(out_dir / "rq1_lighting_subgroup_summary.csv")
            self.assertEqual(set(l_sub["lighting_condition"].unique()), {"day", "night"})
            d2n = pd.read_csv(out_dir / "rq1_day_to_night_shift.csv")
            self.assertEqual(set(d2n["eval_regime"].unique()), {"fixed_topk", "day_calibrated_threshold"})
            self.assertEqual(set(d2n["test_lighting"].unique()), {"day", "night"})
            summary_txt = (out_dir / "proposal_summary.md").read_text(encoding="utf-8")
            self.assertIn("Ban ngày vs Ban đêm", summary_txt)

    def test_cli_lisa_smoke_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "cli_lisa_sign"
            argv = [
                "voi.run",
                "--mode", "proposal",
                "--dataset", "lisa_sign",
                "--run-mode", "smoke_test",
                "--out", str(out_dir),
                "--train-seeds", "17",
                "--device", "cpu",
            ]
            with patch.object(sys, "argv", argv):
                run_cli_main()
            self.assertTrue((out_dir / "status.json").is_file())
            status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
            self.assertTrue(status["complete"])
            self.assertEqual(status["dataset"], "lisa_sign")


if __name__ == "__main__":
    unittest.main()
