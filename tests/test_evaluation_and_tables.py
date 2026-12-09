"""Unit tests for shard merging, 1000-frame slicing, table aggregation, and run_case CLI."""
import hashlib
import importlib
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "evaluation"
TASK3_DIR = REPO_ROOT / "task3"
DATA_DIR = REPO_ROOT / "data"
for p in (str(EVAL_DIR), str(TASK3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import compute_metrics
from aggregate_tables import (
    ABLATION_FAMILIES,
    CORRUPTIONS,
    MAIN_FAMILIES,
    ROBUSTNESS_FAMILIES,
    SEEDS,
    SENSITIVITY_METHODS,
    aggregate_all,
)
from merge_shards import merge
from slice_manifest import slice_frames
from vifb_metrics import METRICS, METRIC_PROTOCOL


class EvaluationAndTablesTests(unittest.TestCase):
    def test_merge_shards_and_slice_1000_and_aggregate_tables(self):
        manifest_full = DATA_DIR / "manifests" / "holdout_all.txt"
        manifest_1000 = DATA_DIR / "manifests" / "holdout1000_seed123.txt"
        full_ids = [int(x) for x in manifest_full.read_text().split()]
        sub_ids = [int(x) for x in manifest_1000.read_text().split()]
        full_sha = hashlib.sha256(manifest_full.read_bytes()).hexdigest()
        sub_sha = hashlib.sha256(manifest_1000.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            df_full = pd.DataFrame(
                {
                    "method": "lace_seed0",
                    "split": "clean",
                    "metric_protocol": METRIC_PROTOCOL,
                    "sample_manifest_sha256": full_sha,
                    "reference_list_sha256": "ref_sha_abc",
                    "fused_checkpoint_sha256": "ckpt_sha_xyz",
                    "shard_count": 2,
                    "shard_index": [i % 2 for i in range(len(full_ids))],
                    "frame_index": full_ids,
                    "CE": [1.0 + (i % 7) * 0.1 for i in full_ids],
                    "EN": [6.5 for _ in full_ids],
                    "MI": [2.2 + (i % 5) * 0.05 for i in full_ids],
                    "AG": [3.5 for _ in full_ids],
                    "SSIM": [0.85 for _ in full_ids],
                    "QCB": [0.55 for _ in full_ids],
                }
            )
            s0 = tpath / "shard0.csv"
            s1 = tpath / "shard1.csv"
            df_full.iloc[0::2].to_csv(s0, index=False)
            df_full.iloc[1::2].to_csv(s1, index=False)

            merged_sum = tpath / "summary_4863.csv"
            merged_frm = tpath / "frames_4863.csv"
            merge([s0, s1], manifest_full, merged_sum, merged_frm)
            self.assertEqual(len(pd.read_csv(merged_frm)), 4863)

            out_sum = tpath / "summary_1000.csv"
            out_frm = tpath / "frames_1000.csv"
            means, cnt = slice_frames(merged_frm, manifest_1000, out_sum, out_frm)
            self.assertEqual(cnt, 1000)
            sliced = pd.read_csv(out_frm)
            self.assertEqual(sliced["sample_manifest_sha256"].iloc[0], sub_sha)
            self.assertEqual(sliced["sliced_from_manifest_sha256"].iloc[0], full_sha)
            expected_ce = float(df_full[df_full["frame_index"].isin(set(sub_ids))]["CE"].mean())
            self.assertAlmostEqual(means["CE"], expected_ce, places=10)

            # Synthetic 27 core + 5 sensitivity aggregation check + SHA mismatch rejection.
            eval_root = tpath / "evaluation"
            all_families = sorted(set(MAIN_FAMILIES) | set(ROBUSTNESS_FAMILIES) | set(ABLATION_FAMILIES))
            for fam in all_families:
                base_val = 1.0 if fam != "lace" else 1.2
                for s in SEEDS:
                    mname = f"{fam}_seed{s}"
                    cases = ["clean"] + (list(CORRUPTIONS) if fam in ROBUSTNESS_FAMILIES else [])
                    for case in cases:
                        cdir = eval_root / mname / case
                        cdir.mkdir(parents=True, exist_ok=True)
                        for sfx, cnt_v in (("4863", 4863), ("1000", 1000)):
                            row = {
                                "method": mname,
                                "split": case,
                                "metric_protocol": METRIC_PROTOCOL,
                                "sample_count": cnt_v,
                                "sample_manifest_sha256": f"msha_{case}_{sfx}",
                                "reference_list_sha256": f"rsha_{case}",
                                **{m: base_val + 0.01 * s for m in METRICS},
                            }
                            pd.DataFrame([row]).to_csv(cdir / f"summary_{sfx}.csv", index=False)

            for sm in SENSITIVITY_METHODS:
                cdir = eval_root / sm / "development"
                cdir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    [
                        {
                            "method": sm,
                            "split": "development",
                            "metric_protocol": METRIC_PROTOCOL,
                            "sample_count": 1309,
                            "sample_manifest_sha256": "msha_dev",
                            "reference_list_sha256": "rsha_dev",
                            **{m: 2.0 for m in METRICS},
                        }
                    ]
                ).to_csv(cdir / "summary_1309.csv", index=False)

            out_tables = tpath / "tables"
            tables = aggregate_all(eval_root, out_tables, include_sensitivity=True)
            self.assertEqual(len(tables["table1_4863"]), len(MAIN_FAMILIES))
            self.assertEqual(len(tables["table2_1000"]), len(ROBUSTNESS_FAMILIES) * (1 + len(CORRUPTIONS)))
            self.assertEqual(len(tables["table3_4863"]), len(ABLATION_FAMILIES))
            self.assertEqual(len(tables["table4_dev1309"]), len(SENSITIVITY_METHODS))
            self.assertTrue((out_tables / "CAMERA_READY_TABLES.md").is_file())

            bad = pd.read_csv(eval_root / "evif_seed0/clean/summary_4863.csv")
            bad["sample_manifest_sha256"] = "CORRUPTED_SHA"
            bad.to_csv(eval_root / "evif_seed0/clean/summary_4863.csv", index=False)
            with self.assertRaises(ValueError):
                aggregate_all(eval_root, out_tables, include_sensitivity=True)

    def test_compute_metrics_closes_direct_reader_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            cfg_path = tpath / "cfg.json"
            deblur_list = tpath / "deblur.txt"
            deblur_list.write_text("dummy\n")
            cfg_path.write_text('{"valid_data_loader":{"type":"HDF5DataLoader","args":{"batch_size":1,"data_file_deblur":"' + str(deblur_list) + '","dataset_kwargs":{}}}}')
            fused_dir = tpath / "fused"
            fused_dir.mkdir()
            cv2.imwrite(str(fused_dir / "frame_0000000000_03_fuse.png"), np.zeros((16, 16), dtype=np.uint8))

            closed = []

            class _FakeReader:
                def __init__(self, args):
                    pass

                def __len__(self):
                    return 1

                def __getitem__(self, idx):
                    return {
                        "sharp_vis_frame": torch.zeros((1, 8, 8), dtype=torch.float32),
                        "sharp_frame": torch.zeros((1, 8, 8), dtype=torch.float32),
                    }

                def close(self):
                    closed.append(True)

            fake_gt_mod = types.ModuleType("utils.gt_reader")
            fake_gt_mod.CleanGTReader = _FakeReader
            patch_mods = {"utils.gt_reader": fake_gt_mod}
            try:
                importlib.import_module("data_loader.data_loaders")
            except Exception:
                dl_pkg = types.ModuleType("data_loader")
                dl_pkg.__path__ = []
                dl_mod = types.ModuleType("data_loader.data_loaders")
                dl_pkg.data_loaders = dl_mod
                patch_mods["data_loader"] = dl_pkg
                patch_mods["data_loader.data_loaders"] = dl_mod
            with mock.patch.dict(sys.modules, patch_mods):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "compute_metrics.py",
                        "--config",
                        str(cfg_path),
                        "--fused_dir",
                        str(fused_dir),
                        "--method",
                        "lace_seed0",
                        "--split",
                        "clean",
                        "--output_csv",
                        str(tpath / "out.csv"),
                        "--gt_reader",
                        "direct",
                    ],
                ):
                    with self.assertRaises(ValueError):
                        compute_metrics.main()
            self.assertEqual(closed, [True])

    def test_run_case_list_and_dry_run(self):
        cp_list = subprocess.run(
            [sys.executable, str(EVAL_DIR / "run_case.py"), "--list"],
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [ln for ln in cp_list.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 142)

        cp_dry = subprocess.run(
            [
                sys.executable,
                str(EVAL_DIR / "run_case.py"),
                "--method",
                "lace_seed0",
                "--case",
                "clean",
                "--checkpoint",
                "/tmp/lace_seed0_ep80.pth",
                "--output-root",
                "/tmp/eval_out",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("evaluate.py", cp_dry.stdout)
        self.assertIn("compute_metrics.py", cp_dry.stdout)
        self.assertIn("merge_shards.py", cp_dry.stdout)
        self.assertIn("slice_manifest.py", cp_dry.stdout)


if __name__ == "__main__":
    unittest.main()
