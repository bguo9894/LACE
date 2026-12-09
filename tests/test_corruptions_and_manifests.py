"""Unit tests for deterministic frame manifests, corruptions, and LACE module laws."""
import ast
import copy
import hashlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import h5py
except ImportError:
    h5py = None
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK3_DIR = REPO_ROOT / "task3"
EVAL_DIR = REPO_ROOT / "evaluation"
DATA_DIR = REPO_ROOT / "data"
for p in (str(TASK3_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.eval_manifest import load_frame_manifest
from utils.protocol import PRIMARY_EPOCH, PROTOCOL_ID, is_primary_checkpoint
from utils.reliability_analysis import effective_mask, map_score
from vifb_metrics import to_uint8


def _optional_pkg_stubs():
    needed = [
        "timm",
        "timm.models",
        "timm.models.layers",
        "torchvision",
        "torchvision.ops",
        "torchvision.transforms",
        "torchvision.models",
        "info_nce",
        "einops",
    ]
    stubs = {}
    for name in needed:
        try:
            importlib.import_module(name)
            continue
        except Exception:
            pass
        mod = types.ModuleType(name)
        mod.__path__ = []
        stubs[name] = mod
    if "timm" in stubs and "timm.models" in stubs:
        stubs["timm"].models = stubs["timm.models"]
        if "timm.models.layers" in stubs:
            stubs["timm.models"].layers = stubs["timm.models.layers"]
            stubs["timm.models.layers"].DropPath = object
            stubs["timm.models.layers"].trunc_normal_ = lambda *a, **kw: None
            stubs["timm.models.layers"].to_2tuple = lambda x: (x, x)
    if "torchvision" in stubs:
        if "torchvision.ops" in stubs:
            stubs["torchvision"].ops = stubs["torchvision.ops"]
            stubs["torchvision.ops"].deform_conv2d = lambda *a, **kw: None
        if "torchvision.transforms" in stubs:
            stubs["torchvision"].transforms = stubs["torchvision.transforms"]
        if "torchvision.models" in stubs:
            stubs["torchvision"].models = stubs["torchvision.models"]
    if "info_nce" in stubs:
        stubs["info_nce"].InfoNCE = object
    return stubs


def _import_lace_modules():
    with mock.patch.dict(sys.modules, _optional_pkg_stubs()):
        mm = importlib.import_module("model.model")
        mc = importlib.import_module("model.controls")
        ld = importlib.import_module("utils.lattice_diagnostics")
        return mm, mc, ld


def _load_inference_fn(name):
    inference_path = TASK3_DIR / "inference.py"
    tree = ast.parse(inference_path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {}
    exec(compile(mod, str(inference_path), "exec"), ns)
    return ns[name], tree


class CorruptionsAndManifestsTests(unittest.TestCase):
    def test_audited_split_and_manifest_sha256s(self):
        expected_shas = {
            DATA_DIR / "split_audit.json": "b964ecb527a6ef8851065de843fa44d34f8f61a21f891fbcf78e20ff5365b344",
            DATA_DIR / "manifests" / "holdout_all.txt": "cf81c2315f3d6109248fd7284b1fb607ff46a5b0308f0f967ab9a5555915d2c2",
            DATA_DIR / "manifests" / "holdout1000_seed123.txt": "87fd928b90fd2e78461f7cd6ea73a18a5b9109794060a19191160f307aec762e",
            DATA_DIR / "manifests" / "development_all1309.txt": "9cd05cb19ea8747dcdb7ccc53e9ba24b3656ec75c7fba6ca7b22c8501cd11dc8",
            DATA_DIR / "manifests" / "gradient_development8_seed123.txt": "9dd04c8d960007945dc08b4f3fe5e607754bab0da44aa37d2228dd55502a1d58",
            DATA_DIR / "manifests" / "severity120_seed123.txt": "5e368f47305268dc53d4b010c88fc81743154c164f4f7e8e3a656dac27ce7d35",
            DATA_DIR / "manifests" / "diagnostic20_seed123.txt": "32b1d65fc770e87f7a4b01851a6f172d7b51bfe38d8d5c06de3ba2f56e536919",
        }
        for path, digest in expected_shas.items():
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, str(path))

        audit = json.loads((DATA_DIR / "split_audit.json").read_text())
        self.assertEqual(len(audit["train_keys"]), 25)
        self.assertEqual(len(audit["development_keys"]), 4)
        self.assertEqual(len(audit["holdout_keys"]), 12)
        self.assertTrue(set(audit["train_keys"]).isdisjoint(audit["development_keys"]))
        self.assertTrue(set(audit["train_keys"]).isdisjoint(audit["holdout_keys"]))
        self.assertTrue(set(audit["development_keys"]).isdisjoint(audit["holdout_keys"]))

    def test_protocol_holdout_guard(self):
        self.assertEqual(PROTOCOL_ID, "aaai_camera_ready80_v1")
        self.assertEqual(PRIMARY_EPOCH, 80)
        cfg = {
            "trainer": {"epochs": 80},
            "safe_training": {"role": "formal", "experiment_protocol": {"id": PROTOCOL_ID, "primary_checkpoint_epoch": 80}},
        }
        self.assertFalse(is_primary_checkpoint(cfg, cfg, {"epoch": 41, "completed_epochs": 40, "next_batch": 0}))
        self.assertFalse(is_primary_checkpoint(cfg, cfg, {"epoch": 80, "completed_epochs": 79, "next_batch": 0}))
        self.assertTrue(is_primary_checkpoint(cfg, cfg, {"epoch": 81, "completed_epochs": 80, "next_batch": 0}))

    def test_manifest_loader_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.txt"
            p.write_text("4\n# comment\n1 # inline\n7\n")
            self.assertEqual(load_frame_manifest(p, 8), [4, 1, 7])
            p.write_text("1\n2\n1\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_frame_manifest(p, 3)
            p.write_text("0\n3\n")
            with self.assertRaisesRegex(ValueError, "outside dataset range"):
                load_frame_manifest(p, 3)

    def test_low_light_applies_post_normalization(self):
        apply_raw, _ = _load_inference_fn("apply_corruption")
        apply_norm, tree = _load_inference_fn("_apply_normalized_ir_corruption")
        tensors = tuple(object() for _ in range(4))
        self.assertEqual(apply_raw(SimpleNamespace(corruption="low_light"), 0, *tensors), tensors)
        self.assertAlmostEqual(apply_norm(SimpleNamespace(corruption="low_light", low_light_factor=0.35), 1.0), 0.35)
        self.assertAlmostEqual(apply_norm(SimpleNamespace(corruption="clean", low_light_factor=0.35), 1.0), 1.0)

        main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        assigns = [
            n
            for n in ast.walk(main_fn)
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "blur_norm" for t in n.targets)
        ]
        norm_ln = next(n.lineno for n in assigns if isinstance(n.value, ast.BinOp))
        corr_ln = next(
            n.lineno
            for n in assigns
            if isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "_apply_normalized_ir_corruption"
        )
        self.assertGreater(corr_ln, norm_ln)

    def test_lattice_laws_ablation_and_controls(self):
        mm, mc, _ = _import_lace_modules()
        LatticeFusionBlock = mm.LatticeFusionBlock
        ConcatConvBlock = mc.ConcatConvBlock
        SpatialGateBlock = mc.SpatialGateBlock
        ReliabilityAttentionBlock = mc.ReliabilityAttentionBlock

        torch.manual_seed(123)
        full = LatticeFusionBlock(4, reliability_floor=0.7, reliability_bias=2.0)
        no_meet = LatticeFusionBlock(4, use_meet=False, reliability_floor=0.7, reliability_bias=2.0)
        no_join = LatticeFusionBlock(4, use_join=False, reliability_floor=0.7, reliability_bias=2.0)
        no_meet.load_state_dict(full.state_dict(), strict=True)
        no_join.load_state_dict(full.state_dict(), strict=True)

        x = torch.rand(2, 4, 8, 8)
        y = torch.rand_like(x)
        for op in (full.soft_meet, full.soft_join):
            torch.testing.assert_close(op(x, y), op(y, x))
            torch.testing.assert_close(op(x, x), x, atol=1e-7, rtol=1e-6)
        self.assertLessEqual(float((full.soft_meet(x, y) - torch.minimum(x, y)).abs().max()), full.tau / 2 + 1e-7)

        _, full_loss, _ = full(x, y)
        _, nm_loss, nm_diag = no_meet(x, y)
        _, nj_loss, _ = no_join(x, y)
        torch.testing.assert_close(nm_loss, full_loss)
        torch.testing.assert_close(nj_loss, full_loss)
        self.assertEqual(torch.count_nonzero(nm_diag["meet"]).item(), 0)

        target = sum(sum(p.numel() for p in LatticeFusionBlock(c).parameters()) for c in (8, 16, 32))
        for cls in (ConcatConvBlock, SpatialGateBlock, ReliabilityAttentionBlock):
            blocks = torch.nn.ModuleList([cls(c) for c in (8, 16, 32)])
            n_params = sum(p.numel() for p in blocks.parameters())
            self.assertLess(abs(n_params / target - 1.0), 0.05)
            for c, blk in zip((8, 16, 32), blocks):
                blk(torch.randn(1, c, 8, 8), torch.randn(1, c, 8, 8)).square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in blk.parameters()))

    def test_diagnostics_do_not_change_forward_or_gradients(self):
        mm, _, ld = _import_lace_modules()
        LatticeFusionBlock = mm.LatticeFusionBlock
        attach = ld.attach
        collect = ld.collect

        a = LatticeFusionBlock(4, reliability_floor=0.7, reliability_bias=2.0)
        b = copy.deepcopy(a)
        parent = torch.nn.Module()
        parent.experimental_fusion_blocks = torch.nn.ModuleList([b])
        attach(parent)
        x = torch.randn(1, 4, 8, 8)
        y = torch.randn_like(x)
        fa, la, _ = a(x, y)
        fb, lb, _ = b(x, y)
        self.assertTrue(torch.equal(fa, fb))
        self.assertTrue(torch.equal(la, lb))
        (fa.square().mean() + 0.001 * la).backward()
        (fb.square().mean() + 0.001 * lb).backward()
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(pa.grad, pb.grad))
        out = collect(parent, {})
        self.assertEqual(set(out["lattice_terms"]), {"idempotency", "absorption", "boundedness", "partial_order"})

    def test_reliability_masks(self):
        x = torch.tensor([[[[0.0, 1.0], [0.0, 2.0]]]])
        y = torch.zeros_like(x)
        mask = effective_mask(x, y).numpy()
        self.assertEqual(mask.sum(), 2)
        self.assertEqual(map_score(np.array([[0.9, 0.7], [0.95, 0.71]]), mask)["auroc"], 1.0)

    @unittest.skipIf(h5py is None, "h5py not installed")
    def test_direct_gt_reader_float_conversion(self):
        from utils.gt_reader import CleanGTReader

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h5 = root / "data.h5"
            lst = root / "list.txt"
            lst.write_text(str(h5) + "\n")
            data = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
            with h5py.File(h5, "w") as h:
                h.attrs["num_imgs"] = 1
                for group in ("gt_images", "vis_images"):
                    h.create_group(group).create_dataset("image000000000", data=data)
            reader = CleanGTReader(dict(data_file_deblur=str(lst), dataset_kwargs=dict(skip_size=0)))
            expected = torch.from_numpy(data.squeeze()).float().unsqueeze(0) / 255
            self.assertTrue(torch.equal(reader[0]["sharp_frame"], expected))
            np.testing.assert_array_equal(to_uint8(reader[0]["sharp_vis_frame"].numpy()), to_uint8(expected.numpy()))
            reader.close()


if __name__ == "__main__":
    unittest.main()
