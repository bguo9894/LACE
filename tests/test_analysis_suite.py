"""Unit tests for the five zero-training analysis modules."""
import hashlib
import importlib
import json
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
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
TASK3_DIR = REPO_ROOT / "task3"
EVAL_DIR = REPO_ROOT / "evaluation"
DATA_DIR = REPO_ROOT / "data"
for p in (str(ANALYSIS_DIR), str(TASK3_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _checkpoint_utils import resolve_final_checkpoint
from edge_and_smoothing_sweep import DEFAULT_KERNELS, evaluate_smoothing_sweep_frame
from flops_counter import count_model_flops, deform_conv2d_flops_formula, summarize_model_params_and_flops
from make_qualitative_grid import _load_reliability_map, build_qualitative_grids
from paired_reliability import bootstrap_ci, compute_paired_scale_metrics, summarize_paired_dataframe
from summarize_gradients import METRIC_COLS as GRAD_METRIC_COLS, summarize_gradient_tables
from utils.protocol import PROTOCOL_ID
from vifb_metrics import METRIC_PROTOCOL


def _optional_pkg_stubs():
    needed = [
        "skimage",
        "skimage.metrics",
        "skimage.transform",
        "skimage.color",
        "timm",
        "timm.models",
        "timm.models.layers",
        "torchvision",
        "torchvision.ops",
        "torchvision.transforms",
        "torchvision.models",
        "info_nce",
        "einops",
        "IPython",
        "h5py",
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
    if "skimage" in stubs and "skimage.metrics" in stubs:
        stubs["skimage"].metrics = stubs["skimage.metrics"]
        stubs["skimage.metrics"].structural_similarity = lambda *a, **kw: 0.0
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
    if "IPython" in stubs:
        stubs["IPython"].embed = lambda *a, **kw: None
    return stubs


class AnalysisSuiteTests(unittest.TestCase):
    def test_flops_counter_formula_and_separation(self):
        f = deform_conv2d_flops_formula((1, 16, 8, 8), (32, 16, 3, 3), (1, 32, 8, 8), groups=1, has_mask=True, has_bias=True)
        n_spat = 64
        self.assertEqual(f["conv_flops"], 2 * n_spat * 32 * 16 * 9)
        self.assertEqual(f["bilinear_flops"], 8 * n_spat * 16 * 9)
        self.assertEqual(f["mask_flops"], n_spat * 16 * 9)
        self.assertEqual(f["bias_flops"], n_spat * 32)
        self.assertEqual(f["total_flops"], f["conv_flops"] + f["bilinear_flops"] + f["mask_flops"] + f["bias_flops"])

        class _Enc(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 4, 3, padding=1, bias=False)

            def get_resblock_features(self, x):
                return self.conv(x)

        class _Synth(nn.Module):
            def __init__(self, post_dec=False):
                super().__init__()
                self.post_dec = post_dec
                self.model_evt_rec = nn.Conv2d(1, 4, 3, padding=1, bias=False)
                self.fusion_enc_vis = _Enc()
                self.fusion_enc_inf = _Enc()
                self.experimental_fusion_blocks = nn.ModuleList([nn.Conv2d(4, 4, 1, bias=False)])
                self.fusion_dec = nn.Conv2d(4, 1, 1, bias=False)
                self.mi_maximizers_inf = nn.Conv2d(4, 4, 1, bias=False)

            def fusion_trainable_modules(self):
                mods = [self.fusion_enc_vis, self.fusion_enc_inf, self.experimental_fusion_blocks, self.fusion_dec]
                if self.post_dec:
                    mods.append(self.mi_maximizers_inf)
                return mods

            def forward(self, x):
                with torch.no_grad():
                    _ = self.model_evt_rec(x)
                fv = self.fusion_enc_vis.get_resblock_features(x)
                fi = self.fusion_enc_inf.get_resblock_features(x)
                out = self.fusion_dec(self.experimental_fusion_blocks[0](fv + fi))
                if self.post_dec:
                    _ = self.mi_maximizers_inf(self.fusion_enc_inf.get_resblock_features(out))
                return out

        x = torch.randn(1, 1, 8, 8)
        res_lace = summarize_model_params_and_flops(_Synth(post_dec=False), (x,))
        self.assertEqual(res_lace["unhandled_heavy_ops"], [])
        self.assertGreater(res_lace["params"]["unused_inherited_params"], 0)
        self.assertEqual(res_lace["flops"]["evif_post_decoder_mi_max_flops"], 0)
        self.assertEqual(res_lace["flops"]["total_forward_flops"], res_lace["flops"]["inference_essential_flops"])

        res_evif = summarize_model_params_and_flops(_Synth(post_dec=True), (x,))
        self.assertGreater(res_evif["flops"]["evif_post_decoder_mi_max_flops"], 0)
        self.assertGreater(res_evif["flops"]["total_forward_flops"], res_evif["flops"]["inference_essential_flops"])

        @torch.library.custom_op("lace_public_test::fake_deform_conv2d", mutates_args=())
        def fake_deform(inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.zeros((inp.shape[0], w.shape[0], inp.shape[2], inp.shape[3]), dtype=inp.dtype, device=inp.device)

        @fake_deform.register_fake
        def _(inp, w):
            return torch.empty((inp.shape[0], w.shape[0], inp.shape[2], inp.shape[3]), dtype=inp.dtype, device=inp.device)

        class _WithDeform(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", torch.randn(4, 2, 3, 3))

            def forward(self, inp):
                return fake_deform(inp, self.w)

        inp_def = torch.randn(1, 2, 6, 6)
        unhandled = count_model_flops(_WithDeform(), (inp_def,))
        self.assertTrue(any("fake_deform_conv2d" in op for op in unhandled["unhandled_heavy_ops"]))

    def test_paired_reliability_metrics_and_bootstrap(self):
        rc = np.full((32, 32), 0.94, dtype=np.float64)
        rk = np.full((32, 32), 0.92, dtype=np.float64)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:16, 8:24] = True
        rk[mask] = 0.70

        m = compute_paired_scale_metrics(rc, rk, mask, floor=0.7)
        self.assertLess(m["delta_r"], 0.0)
        self.assertAlmostEqual(m["mean_delta_r_affected"], -0.24, places=6)
        self.assertAlmostEqual(m["did"], -0.22, places=6)
        self.assertAlmostEqual(m["raw_auroc"], 1.0, places=6)
        self.assertAlmostEqual(m["floor_saturation_frac"], 0.125, places=6)

        vals = np.linspace(-0.25, -0.05, 40)
        cids = np.array([f"set08/V{i // 4}" for i in range(40)])
        p1, l1, h1 = bootstrap_ci(vals, cluster_ids=None, n_boot=200, seed=7)
        p2, l2, h2 = bootstrap_ci(vals, cluster_ids=None, n_boot=200, seed=7)
        self.assertEqual((p1, l1, h1), (p2, l2, h2))
        cp, cl, ch = bootstrap_ci(vals, cluster_ids=cids, n_boot=200, seed=7)
        self.assertLessEqual(cl, cp)
        self.assertLessEqual(cp, ch)

        df = pd.DataFrame(
            [
                {
                    "method": "lace_seed0",
                    "sample_id": f"set0{i % 3}/V001:{i}",
                    "in_severity120": i < 4,
                    "corruption": "ir_blur",
                    "severity": "nominal",
                    "modality": "ir",
                    "scale": 0,
                    **m,
                }
                for i in range(6)
            ]
        )
        summ = summarize_paired_dataframe(df, n_boot=50, seed=123)
        self.assertEqual(int(summ["n_frames"].iloc[0]), 6)

    def test_gradient_summary_edge_sweep_and_qualitative_grid(self):
        rows = []
        for s in (0, 1, 2):
            for ep in (1, 20, 40, 80):
                for grp in ("evidence_heads", "reliability_heads", "merge_blocks", "shared_enc_dec", "all_fusion_trainable"):
                    rows.append(
                        {
                            "protocol": PROTOCOL_ID,
                            "seed": s,
                            "epoch": ep,
                            "param_group": grp,
                            "model_unchanged": True,
                            **{c: 0.1 * (s + 1) for c in GRAD_METRIC_COLS},
                        }
                    )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gcsv = tpath / "gradient_summary.csv"
            pd.DataFrame(rows).to_csv(gcsv, index=False)
            gs = summarize_gradient_tables([gcsv])
            self.assertEqual(len(gs), 20)

        yy, xx = np.mgrid[0:64, 0:64]
        vis = np.where(((xx // 8) + (yy // 8)) % 2 == 0, 220, 35).astype(np.uint8)
        ir = np.clip(xx * 3.5, 0, 255).astype(np.uint8)
        fused = np.clip(0.6 * vis + 0.4 * ir, 0, 255).astype(np.uint8)
        sweep = evaluate_smoothing_sweep_frame(fused, vis, ir, kernels=DEFAULT_KERNELS, compute_vifb=True)
        self.assertEqual([r["variant"] for r in sweep], ["none", "k3_s0.5", "k5_s1.0", "k7_s1.5"])
        self.assertTrue(all(r["metric_protocol"] == METRIC_PROTOCOL for r in sweep))
        ags = [r["AG"] for r in sweep]
        self.assertTrue(all(ags[i] > ags[i + 1] for i in range(len(ags) - 1)))

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            for sub, fname in (
                ("vis", "frame_0000000005_01_vis.png"),
                ("ir", "frame_0000000005_02_inf.png"),
                ("lace", "frame_0000000005_03_fuse.png"),
            ):
                d = tpath / sub
                d.mkdir()
                cv2.imwrite(str(d / fname), vis if sub != "ir" else ir)
            rel_c = tpath / "rel_c" / "shard0"
            rel_k = tpath / "rel_k" / "shard1"
            rel_c.mkdir(parents=True)
            rel_k.mkdir(parents=True)
            np.savez_compressed(rel_c / "frame_0000000005_raw.npz", reliability_evt_level0=np.full((1, 1, 16, 16), 0.9, dtype=np.float32))
            np.savez_compressed(rel_k / "frame_0000000005_raw.npz", reliability_evt_level0=np.full((1, 1, 16, 16), 0.7, dtype=np.float32))
            loaded = _load_reliability_map(tpath / "rel_c", 5, "reliability_evt", 0)
            self.assertEqual(loaded.shape, (16, 16))
            written = build_qualitative_grids(
                methods=[("VIS", tpath / "vis"), ("IR", tpath / "ir"), ("LACE", tpath / "lace")],
                indices=[5],
                output_dir=tpath / "qual",
                roi=(8, 8, 16, 16),
                clean_rel_dir=tpath / "rel_c",
                corrupt_rel_dir=tpath / "rel_k",
                rel_layer=0,
            )
            grid = cv2.imread(str(written[0]))
            self.assertEqual(grid.shape[1], 4 * 64)

    def test_checkpoint_resolver_supports_runs_and_hf_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            run_root = tpath / "runs"
            ckpt_dir = tpath / "ckpts"
            hf_ckpt = ckpt_dir / "stage3" / "lace_seed0_ep80.pth"
            hf_ckpt.parent.mkdir(parents=True)
            hf_ckpt.write_bytes(b"hf")
            self.assertEqual(resolve_final_checkpoint(run_root, "lace_seed0", checkpoints_dir=ckpt_dir), hf_ckpt)

            formal_ckpt = run_root / "formal" / "lace_seed0_resume_1" / "models" / "lace_seed0" / "run" / "checkpoint-epoch80.pth"
            formal_ckpt.parent.mkdir(parents=True)
            formal_ckpt.write_bytes(b"formal")
            self.assertEqual(resolve_final_checkpoint(run_root, "lace_seed0", checkpoints_dir=ckpt_dir), formal_ckpt)

            with mock.patch.dict(sys.modules, _optional_pkg_stubs()):
                cgr = importlib.import_module("checkpoint_gradients_readonly")
                cgr = importlib.reload(cgr)
                default_manifest = DATA_DIR / "manifests" / "gradient_development8_seed123.txt"
                self.assertEqual(
                    cgr._select_dev_indices(1309, 8, str(default_manifest)),
                    [78, 107, 178, 220, 545, 548, 776, 834],
                )
            self.assertEqual(
                hashlib.sha256(default_manifest.read_bytes()).hexdigest(),
                "9dd04c8d960007945dc08b4f3fe5e607754bab0da44aa37d2228dd55502a1d58",
            )


if __name__ == "__main__":
    unittest.main()
