"""Unit tests for scripts/prepare_configs.py and scripts/download_checkpoints.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from download_checkpoints import load_sha256sums, select_files, verify_files
from prepare_configs import _assert_no_placeholders, materialize_configs


class ConfigGeneratorTests(unittest.TestCase):
    def test_prepare_configs_materializes_all_stages_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            data_root = tpath / "data_root"
            runs_root = tpath / "runs_root"
            splits_out = tpath / "splits_local"
            configs_out = tpath / "configs_local"

            generated = materialize_configs(
                data_root=data_root,
                runs_root=runs_root,
                splits_out=splits_out,
                configs_out=configs_out,
            )
            # 1 task1 + 1 task2 + 32 * 3 task3 = 98
            self.assertEqual(len(generated), 98)

            for split_file in ("train_evt.txt", "train_deblur.txt", "development_evt.txt", "development_deblur.txt", "holdout_evt.txt", "holdout_deblur.txt"):
                sp = splits_out / split_file
                self.assertTrue(sp.is_file())
                lines = [ln.strip() for ln in sp.read_text().splitlines() if ln.strip()]
                self.assertTrue(all(ln.startswith(str(data_root.resolve()) + "/") for ln in lines))

            for cfg_path in generated:
                cfg = json.loads(cfg_path.read_text())
                _assert_no_placeholders(cfg, str(cfg_path))

            lace_train = json.loads((configs_out / "task3" / "train" / "lace_seed1.json").read_text())
            self.assertEqual(lace_train["name"], "lace_seed1")
            self.assertEqual(lace_train["safe_training"]["seed"], 1)
            self.assertEqual(lace_train["safe_training"]["additional_checkpoint_epochs"], [1])
            self.assertIn("development_evt.txt", lace_train["valid_data_loader"]["args"]["data_file"])

            lace_holdout = json.loads((configs_out / "task3" / "holdout" / "lace_seed2.json").read_text())
            self.assertEqual(lace_holdout["safe_training"]["seed"], 2)
            self.assertIn("holdout_evt.txt", lace_holdout["valid_data_loader"]["args"]["data_file"])

            tau_cfg = json.loads((configs_out / "task3" / "development" / "sensitivity_tau_0.01_seed0.json").read_text())
            self.assertEqual(tau_cfg["arch"]["type"], "Full_rebuttal_lace_sensitivity_model")
            self.assertEqual(tau_cfg["arch"]["args"]["tau"], 0.01)

    def test_checkpoint_manifest_and_selector(self):
        entries = load_sha256sums()
        self.assertEqual(len(entries), 29)
        self.assertEqual(len(select_files(entries, group="all")), 29)
        self.assertEqual(len(select_files(entries, group="lace")), 5)
        self.assertEqual(len(select_files(entries, group="evif")), 5)
        self.assertEqual(len(select_files(entries, group="controls")), 9)
        self.assertEqual(len(select_files(entries, group="ablations")), 12)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p = out_dir / "stage1" / "task1_e2vid_ep83.pth"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                verify_files(out_dir, ["stage1/task1_e2vid_ep83.pth"], dict(entries))


if __name__ == "__main__":
    unittest.main()
