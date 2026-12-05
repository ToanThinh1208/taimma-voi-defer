import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from voi.data import build_proposal_manifest, read_image, roi_crop_correlation
from voi.lisa import (
    _draw_light_patch,
    _read_lisa_csv,
    create_synthetic_lisa_light_dataset,
    create_synthetic_lisa_sign_dataset,
    lisa_light_root,
    lisa_sign_root,
    scan_lisa_light_tracks_pre_dedup,
    scan_lisa_sign_tracks_pre_dedup,
)
from voi.proposal_pipeline import download_kaggle_dataset, run_proposal_all, setup_notebook_run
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

    def test_lisa_sign_root_multiple_frame_csvs_and_sibling_images(self):
        cfg = yaml.safe_load((REPO / "configs/lisa_sign.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "multi_csv_sign"
            (root / "vid0").mkdir(parents=True)
            (root / "vid1").mkdir(parents=True)
            # Multiple frameAnnotations*.csv without allAnnotations.csv -> must resolve to root.
            (root / "vid0/frameAnnotations.csv").write_text("Filename;Annotation tag\n", encoding="utf-8")
            (root / "vid1/frameAnnotations.csv").write_text("Filename;Annotation tag\n", encoding="utf-8")
            from PIL import Image

            Image.new("RGB", (32, 32), (100, 120, 140)).save(root / "vid0/sample.png")
            resolved = lisa_sign_root(root)
            self.assertEqual(resolved.resolve(), root.resolve())

            # Sibling annotations/allAnnotations.csv + BOM + underscored headers.
            sib_root = Path(d) / "sibling_sign"
            create_synthetic_lisa_sign_dataset(sib_root, n_classes=3, tracks_per_class=6, seed=23)
            ann_dir = sib_root / "annotations"
            ann_dir.mkdir(parents=True)
            orig_csv = sib_root / "allAnnotations.csv"
            df_raw = pd.read_csv(orig_csv, sep=";", dtype=str, keep_default_na=False)
            df_raw.columns = [
                "filename",
                "annotation_tag",
                "upper_left_corner_x",
                "upper_left_corner_y",
                "lower_right_corner_x",
                "lower_right_corner_y",
                "occluded,on_another_road",
                "origin_file",
                "origin_frame_number",
                "origin_track",
                "origin_track_frame_number",
            ]
            bom_csv = ann_dir / "allAnnotations.csv"
            bom_csv.write_bytes(b"\xef\xbb\xbf" + df_raw.to_csv(sep=";", index=False).encode("utf-8"))
            orig_csv.unlink()

            parsed_df = _read_lisa_csv(bom_csv)
            self.assertIn("annotation_tag", parsed_df.columns)
            self.assertIn("origin_track", parsed_df.columns)
            self.assertIn("x1", parsed_df.columns)

            sib_resolved = lisa_sign_root(sib_root)
            self.assertEqual(sib_resolved.resolve(), sib_root.resolve())
            pre_df, _, meta = scan_lisa_sign_tracks_pre_dedup(sib_root, cfg)
            self.assertEqual(meta["num_classes"], 3)
            self.assertGreaterEqual(len(pre_df), 18)

    def test_setup_notebook_run_kagglehub_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "dl_lisa_sign"
            out_dir = Path(d) / "out_nb"
            create_synthetic_lisa_sign_dataset(data_dir, n_classes=3, tracks_per_class=6, seed=17)

            mock_download = MagicMock(return_value=str(data_dir))
            fake_kagglehub = SimpleNamespace(dataset_download=mock_download)
            orig_is_dir = Path.is_dir

            def _fake_is_dir(path_self):
                if path_self.as_posix().endswith("/kaggle/input"):
                    return False
                return orig_is_dir(path_self)

            env_updates = {
                "VOI_DATA": "",
                "VOI_KAGGLE_DATASET": "",
                "VOI_AUTO_DOWNLOAD_KAGGLEHUB": "1",
                "VOI_PROPOSAL_OUT": str(out_dir),
            }
            with patch.dict(os.environ, env_updates, clear=False), patch.dict(
                sys.modules, {"kagglehub": fake_kagglehub}
            ), patch.object(Path, "is_dir", _fake_is_dir):
                ctx = setup_notebook_run(
                    run_mode="full",
                    repo=REPO,
                    dataset="lisa_sign",
                    train_seeds=[17],
                )

            mock_download.assert_called_once_with("omkarnadkarni/lisa-traffic-sign")
            self.assertEqual(Path(ctx["data_root"]).resolve(), data_dir.resolve())

    def test_download_kaggle_dataset_batch_disables_kaggle_cache_and_restores_env(self):
        observed_flags = []

        def _fake_download(slug):
            observed_flags.append(os.environ.get("DISABLE_KAGGLE_CACHE"))
            return f"/tmp/dl/{slug}"

        fake_kagglehub = SimpleNamespace(dataset_download=_fake_download)
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, clear=False), patch.dict(
            sys.modules, {"kagglehub": fake_kagglehub}
        ):
            os.environ.pop("DISABLE_KAGGLE_CACHE", None)
            out = download_kaggle_dataset("omkarnadkarni/lisa-traffic-sign")

        self.assertEqual(out, "/tmp/dl/omkarnadkarni/lisa-traffic-sign")
        self.assertEqual(observed_flags, ["1"])
        self.assertNotIn("DISABLE_KAGGLE_CACHE", os.environ)

    def test_download_kaggle_dataset_backend_error_fallback_and_subprocess_fallback(self):
        calls = []

        def _retry_ok(slug):
            calls.append((slug, os.environ.get("DISABLE_KAGGLE_CACHE")))
            if len(calls) == 1:
                raise RuntimeError(
                    'POST failed with: {"errors":["New Datasets cannot be attached in non-interactive sessions."]}'
                )
            return "/tmp/http_dl"

        fake_kagglehub = SimpleNamespace(dataset_download=_retry_ok)
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DISABLE_KAGGLE_CACHE": "0"}, clear=False), patch.dict(
            sys.modules, {"kagglehub": fake_kagglehub}
        ):
            out = download_kaggle_dataset("omkarnadkarni/lisa-traffic-sign")
            self.assertEqual(os.environ.get("DISABLE_KAGGLE_CACHE"), "0")
        self.assertEqual(out, "/tmp/http_dl")
        self.assertEqual(calls, [("omkarnadkarni/lisa-traffic-sign", "0"), ("omkarnadkarni/lisa-traffic-sign", "1")])

        # When both in-process attempts fail, clean subprocess fallback must strip Kaggle attach/proxy env vars.
        def _always_fail(_slug):
            raise RuntimeError("backend attach failed")

        fake_fail_kh = SimpleNamespace(dataset_download=_always_fail)
        fake_proc = SimpleNamespace(stdout="Downloading...\n__VOI_KAGGLEHUB_PATH__=/tmp/subproc_dl\n")
        with patch.dict(
            os.environ,
            {
                "KAGGLE_KERNEL_RUN_TYPE": "Batch",
                "KAGGLE_DATA_PROXY_TOKEN": "tok",
                "KAGGLE_CACHE_MOUNT_FOLDER": "/kaggle/input",
            },
            clear=False,
        ), patch.dict(sys.modules, {"kagglehub": fake_fail_kh}), patch(
            "voi.proposal_pipeline.subprocess.run", return_value=fake_proc
        ) as mock_sub:
            out_sub = download_kaggle_dataset("mbornoe/lisa-traffic-light-dataset")

        self.assertEqual(out_sub, "/tmp/subproc_dl")
        sub_env = mock_sub.call_args.kwargs["env"]
        self.assertEqual(sub_env.get("DISABLE_KAGGLE_CACHE"), "1")
        self.assertNotIn("KAGGLE_KERNEL_RUN_TYPE", sub_env)
        self.assertNotIn("KAGGLE_DATA_PROXY_TOKEN", sub_env)
        self.assertNotIn("KAGGLE_CACHE_MOUNT_FOLDER", sub_env)

    def test_lisa_light_root_nested_kaggle_input_layout(self):
        with tempfile.TemporaryDirectory() as d:
            kaggle_input = Path(d) / "input"
            nested_root = kaggle_input / "datasets" / "mbornoe" / "lisa-traffic-light-dataset"
            create_synthetic_lisa_light_dataset(nested_root, tracks_per_clip_per_class=2, seed=17)

            resolved = lisa_light_root(kaggle_input)
            self.assertEqual(resolved.resolve(), nested_root.resolve())

    def test_lisa_sign_csv_sign_type_header_alias(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "allAnnotations.csv"
            csv_path.write_text(
                "Filename;Sign Type;Upper Left X;Upper Left Y;Lower Right X;Lower Right Y;Origin track\n"
                "vid0/f0.png;stop;10;12;30;32;stop_001.avi\n",
                encoding="utf-8",
            )
            df = _read_lisa_csv(csv_path)
            self.assertIn("annotation_tag", df.columns)
            self.assertEqual(df.loc[0, "annotation_tag"], "stop")
            self.assertEqual(df.loc[0, "x1"], "10")


def _create_realistic_kaggle_lisa_light_dataset(root_dir: Path, seed: int = 17) -> None:
    """Create a realistic nested Kaggle mbornoe/lisa-traffic-light-dataset layout with clip-level Origin track."""
    rng = np.random.default_rng(int(seed))
    W, H = 220, 140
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
    frame_nums = [0, 2, 4, 5, 7, 9, 11, 13, 15, 17]

    for split_dir, clip_name, lighting in clips:
        frames_dir = root_dir / split_dir / split_dir / clip_name / "frames"
        ann_dir = root_dir / "Annotations" / "Annotations" / split_dir / clip_name
        frames_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        bg_base = (125, 135, 145) if lighting == "day" else (18, 22, 32)
        fn_prefix = "dayTraining" if lighting == "day" else "nightTraining"
        clip_origin = f"{split_dir}/{clip_name}/{clip_name}.mp4"
        clip_rows = []

        # Two tracks per class per clip sharing every frame, plus 1 transition track in dayClip1.
        track_specs = []
        for c_idx, cname in enumerate(classes):
            for rep in range(2):
                slot = c_idx * 2 + rep
                x0 = 12 + slot * 32
                y0 = 15 + (slot % 2) * 28
                track_specs.append((cname, cname, x0, y0, rep == 0))
        if clip_name == "dayClip1":
            track_specs.append(("go", "warning", 190, 20, False))

        for f_idx, f_num in enumerate(frame_nums):
            img_name = f"{clip_name}--{f_num:05d}.jpg"
            bg = tuple(int(max(0, min(255, v + rng.integers(-6, 7)))) for v in bg_base)
            im = Image.new("RGB", (W, H), bg)
            draw = ImageDraw.Draw(im)

            for t_i, (tag0, tag1, bx0, by0, has_drop) in enumerate(track_specs):
                if has_drop and f_num == 4:
                    # Simulate a 3-frame gap (2 -> 5) that still links within track_max_frame_gap=3.
                    continue
                cur_tag = tag0 if f_num < 10 else tag1
                dx = int(round(f_idx * 0.8))
                dy = int(round((f_idx * 0.4) if (t_i % 2 == 0) else 0))
                w = 14 + (f_idx // 3)
                h = 28 + (f_idx // 2)
                box = (bx0 + dx, by0 + dy, bx0 + dx + w, by0 + dy + h)
                _draw_light_patch(draw, cur_tag, box, lighting)
                clip_rows.append((
                    f"{fn_prefix}/{img_name}", cur_tag, *box,
                    clip_origin, f_num, clip_origin, f_num,
                ))

            im.save(frames_dir / img_name)

        pd.DataFrame(clip_rows, columns=cols).to_csv(ann_dir / "frameAnnotationsBOX.csv", sep=";", index=False)

    # Decoy dayClip10 frame sharing basename with dayClip1 to ensure clip_hint avoids substring collisions.
    decoy10_dir = root_dir / "dayTrain" / "dayTrain" / "dayClip10" / "frames"
    decoy10_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (W, H), (240, 20, 20)).save(decoy10_dir / "dayClip1--00000.jpg")

    # Duplicate sample-dayClip1 archive that must be skipped/deprioritized.
    sample_dir = root_dir / "sample-dayClip1" / "sample-dayClip1"
    (sample_dir / "frames").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (W, H), (20, 20, 240)).save(sample_dir / "frames" / "dayClip1--00000.jpg")
    pd.DataFrame(
        [("dayTraining/dayClip1--00000.jpg", "stop", 10, 10, 30, 50, "sample-dayClip1", 0, "sample-dayClip1", 0)],
        columns=cols,
    ).to_csv(sample_dir / "frameAnnotationsBOX.csv", sep=";", index=False)


class LisaLightClipLevelTest(unittest.TestCase):
    def test_lisa_light_clip_level_origin_track_geometric_tracking_and_sample_skip(self):
        cfg = yaml.safe_load((REPO / "configs/lisa_light.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "lisa_light_kaggle"
            _create_realistic_kaggle_lisa_light_dataset(data_dir, seed=17)

            pre_df, excl_df, meta = scan_lisa_light_tracks_pre_dedup(data_dir, cfg)
            self.assertEqual(meta["dataset"], "lisa_light")
            self.assertEqual(meta["track_association_mode"], "geometric_iou")
            self.assertEqual(meta["num_classes"], 3)
            # 6 clips * 3 classes * 2 tracks = 36 stable tracks; 1 transition track excluded.
            self.assertEqual(len(pre_df), 36)
            self.assertIn("state_transition_in_track", set(excl_df["reason"].astype(str)))
            self.assertTrue(all("sample-" not in p for p in meta["source_csv_files"]))
            self.assertTrue(all("sample-" not in p for p in pre_df["frame0"].astype(str)))
            self.assertTrue(all("dayClip10" not in p for p in pre_df[pre_df["origin_file"] == "dayClip1"]["frame0"].astype(str)))

            pilot_info = {"pilot_ids": [], "pilot_pixel_hashes": [], "source": "not_applicable_non_gtsrb"}
            pool, _, _, summary = build_proposal_manifest(pre_df, pilot_info, cfg, excl_df, pre_df)
            self.assertEqual(summary["outer_split_group_effective"], "clip")
            self.assertEqual(summary["lighting_counts"], {"day": 18, "night": 18})
            clip_folds = pool.groupby("origin_file")["outer_fold"].nunique()
            self.assertTrue((clip_folds == 1).all())

    def test_lisa_light_constant_or_missing_track_frame_number_fallback(self):
        cfg = yaml.safe_load((REPO / "configs/lisa_light.yaml").read_text(encoding="utf-8"))
        cfg["lisa"]["min_tracks_per_class"] = 2
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "lisa_light_fallback"
            frames_dir = data_dir / "dayTrain" / "dayClip1" / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            cols = [
                "Filename", "Annotation tag", "Upper left corner X", "Upper left corner Y",
                "Lower right corner X", "Lower right corner Y",
                "Origin file", "Origin frame number", "Origin track", "Origin track frame number",
            ]
            rows = []
            for f_num in (0, 2, 4, 6, 9, 12, 15):
                fn = f"dayClip1--{f_num:05d}.jpg"
                im = Image.new("RGB", (160, 120), (120, 130, 140))
                draw = ImageDraw.Draw(im)
                _draw_light_patch(draw, "go", (20, 20, 36, 52), "day")
                _draw_light_patch(draw, "stop", (90, 20, 106, 52), "day")
                _draw_light_patch(draw, "go", (20, 70, 36, 102), "day")
                _draw_light_patch(draw, "stop", (90, 70, 106, 102), "day")
                im.save(frames_dir / fn)
                for tag, bx in [("go", (20, 20, 36, 52)), ("stop", (90, 20, 106, 52)), ("go", (20, 70, 36, 102)), ("stop", (90, 70, 106, 102))]:
                    # Constant "0" in Origin track frame number, empty Origin frame number -> filename fallback.
                    rows.append((f"dayTraining/{fn}", tag, *bx, "dayClip1.mp4", "", "dayClip1.mp4", "0"))
            pd.DataFrame(rows, columns=cols).to_csv(data_dir / "dayTrain" / "dayClip1" / "frameAnnotationsBOX.csv", sep=";", index=False)

            pre_df, _, meta = scan_lisa_light_tracks_pre_dedup(data_dir, cfg)
            self.assertEqual(len(pre_df), 4)
            self.assertEqual(meta["track_association_mode"], "geometric_iou")
            self.assertGreater(meta["frame_num_source_counts"]["filename_frame_number_fallback"], 0)

    def test_lisa_light_clip_level_end_to_end_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            data_dir = Path(d) / "lisa_light_kaggle"
            out_dir = Path(d) / "out_lisa_light_clip"
            _create_realistic_kaggle_lisa_light_dataset(data_dir, seed=23)
            res = run_proposal_all(
                data_path=data_dir,
                out_dir=out_dir,
                config_path=REPO / "configs/lisa_light.yaml",
                run_mode="smoke_test",
                smoke_data_mode="dataset",
                device_str="cpu",
            )
            self.assertTrue(res["s5"]["complete"])
            self.assertEqual(res["s1"]["inventory_summary"].get("track_association_mode"), "geometric_iou")
            for fname in (
                "rq1_lighting_subgroup_summary.csv",
                "rq1_day_to_night_shift.csv",
                "rq2_lighting_oracle_comparison.csv",
                "table_rq3_lighting_tradeoff.csv",
                "figure_lighting_day_vs_night.png",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

    def test_lisa_light_notebook_valid_structure(self):
        nb_path = REPO / "notebooks" / "run_voi_defer_lisa_light.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 8)
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")
        code_cells = nb["cells"][1:]
        self.assertEqual(len(code_cells), 7)
        cell0_src = "".join(code_cells[0]["source"])
        self.assertIn('"lisa_light"', cell0_src)
        self.assertIn('"mbornoe/lisa-traffic-light-dataset"', cell0_src)
        for idx, cell in enumerate(code_cells):
            self.assertEqual(cell["cell_type"], "code")
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            ast.parse("".join(cell["source"]), filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
