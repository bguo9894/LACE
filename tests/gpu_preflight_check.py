#!/usr/bin/env python3
"""Preflight check: instantiate Stages 1-3 models, audit FLOPs, and optionally strict=True load all 29 weights."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK1_DIR = REPO_ROOT / "task1"
TASK2_DIR = REPO_ROOT / "task2"
TASK3_DIR = REPO_ROOT / "task3"
ANALYSIS_DIR = REPO_ROOT / "analysis"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(ANALYSIS_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from download_checkpoints import load_sha256sums, sha256_file
from flops_counter import summarize_model_params_and_flops


def _load_stage_arch_module(stage_dir):
    # Each stage uses local package names (`model`, `utils`, `base`); isolate sys.path per stage.
    stage_str = str(stage_dir)
    for other in (str(TASK1_DIR), str(TASK2_DIR), str(TASK3_DIR)):
        while other in sys.path:
            sys.path.remove(other)
    for mod_prefix in ("model", "utils", "base", "data_loader", "trainer", "logger", "parse_config"):
        for k in [name for name in list(sys.modules) if name == mod_prefix or name.startswith(mod_prefix + ".")]:
            del sys.modules[k]
    sys.path.insert(0, stage_str)
    import importlib
    return importlib.import_module("model.model")


def _extract_state_dict(path):
    cp = torch.load(path, map_location="cpu", weights_only=False)
    sd = cp["state_dict"] if isinstance(cp, dict) and "state_dict" in cp else cp
    return {k.removeprefix("module."): v for k, v in sd.items()}


def check_splits_and_hdf5(splits_dir):
    import h5py

    if os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() != "FALSE":
        raise RuntimeError("Set HDF5_USE_FILE_LOCKING=FALSE before reading HDF5 splits")
    for split_name in ("train", "development", "holdout"):
        evt_lines = [ln.strip() for ln in (splits_dir / f"{split_name}_evt.txt").read_text().splitlines() if ln.strip()]
        deb_lines = [ln.strip() for ln in (splits_dir / f"{split_name}_deblur.txt").read_text().splitlines() if ln.strip()]
        if not evt_lines or len(evt_lines) != len(deb_lines):
            raise RuntimeError(f"Invalid split list lengths for {split_name}")
        for e, d in zip(evt_lines, deb_lines):
            if not Path(e).is_file() or not Path(d).is_file():
                raise FileNotFoundError(f"Missing HDF5 file: {e} or {d}")
        with h5py.File(deb_lines[0], "r") as hf:
            first_blur = next(iter(hf["blur_images"].values()))
            if not all(k in first_blur.attrs for k in ("start_idx", "mid_idx", "end_idx")):
                raise RuntimeError(f"Missing HDF5 index cache attrs in {deb_lines[0]}")


def check_models_and_checkpoints(device_str="cuda", checkpoints_dir=None, run_flops=True):
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; pass --device cpu for CPU preflight.")
    if device_str == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    dev = torch.device(device_str)

    checksums = dict(load_sha256sums())
    results = {"device": device_str, "checkpoints_checked": 0, "models": {}}

    # Stage 1
    cfg1 = json.loads((REPO_ROOT / "configs" / "task1" / "e2vid.json").read_text())
    arch1 = _load_stage_arch_module(TASK1_DIR)
    m1 = getattr(arch1, cfg1["arch"]["type"])(**copy.deepcopy(cfg1["arch"]["args"]))
    if checkpoints_dir is not None:
        rel1 = "stage1/task1_e2vid_ep83.pth"
        p1 = Path(checkpoints_dir) / rel1
        if not p1.is_file():
            raise FileNotFoundError(f"Missing core checkpoint: {p1}")
        if sha256_file(p1) != checksums[rel1]:
            raise ValueError(f"SHA256 mismatch: {p1}")
        m1.load_state_dict(_extract_state_dict(p1), strict=True)
        results["checkpoints_checked"] += 1
        print(f"[preflight] verified {rel1} ({results['checkpoints_checked']}/29)", file=sys.stderr, flush=True)
    results["models"]["stage1"] = cfg1["arch"]["type"]
    del m1

    # Stage 2
    cfg2 = json.loads((REPO_ROOT / "configs" / "task2" / "efnet_deblur.json").read_text())
    arch2 = _load_stage_arch_module(TASK2_DIR)
    m2 = getattr(arch2, cfg2["arch"]["type"])(**copy.deepcopy(cfg2["arch"]["args"]))
    if checkpoints_dir is not None:
        rel2 = "stage2/task2_efnet_deblur_ep240_seed123.pth"
        p2 = Path(checkpoints_dir) / rel2
        if not p2.is_file():
            raise FileNotFoundError(f"Missing core checkpoint: {p2}")
        if sha256_file(p2) != checksums[rel2]:
            raise ValueError(f"SHA256 mismatch: {p2}")
        m2.load_state_dict(_extract_state_dict(p2), strict=True)
        results["checkpoints_checked"] += 1
        print(f"[preflight] verified {rel2} ({results['checkpoints_checked']}/29)", file=sys.stderr, flush=True)
    results["models"]["stage2"] = cfg2["arch"]["type"]
    del m2

    # Stage 3
    arch3 = _load_stage_arch_module(TASK3_DIR)
    core_map = {
        "evif": "evif.json",
        "lace": "lace.json",
        "concat": "concat.json",
        "spatial_gate": "spatial_gate.json",
        "attention": "attention.json",
        "no_reg": "ablation_no_reg.json",
        "no_reliability": "ablation_no_reliability.json",
        "no_meet": "ablation_no_meet.json",
        "no_join": "ablation_no_join.json",
    }

    blur = torch.rand(1, 1, 64, 64, device=dev)
    evt = torch.randn(1, 10, 64, 64, device=dev)
    hist = torch.randn(1, 6, 10, 64, 64, device=dev)
    prev = torch.randn(1, 20, 10, 64, 64, device=dev)

    for fam, tpl_name in core_map.items():
        cfg3 = json.loads((REPO_ROOT / "configs" / "task3" / "core" / tpl_name).read_text())
        arch_type = cfg3["arch"]["type"]
        arch_args = copy.deepcopy(cfg3["arch"]["args"])

        mod = getattr(arch3, arch_type)(**copy.deepcopy(arch_args))
        if checkpoints_dir is not None:
            for seed in (0, 1, 2):
                rel = f"stage3/{fam}_seed{seed}_ep80.pth"
                ckpt_p = Path(checkpoints_dir) / rel
                if not ckpt_p.is_file():
                    raise FileNotFoundError(f"Missing core checkpoint: {ckpt_p}")
                if sha256_file(ckpt_p) != checksums[rel]:
                    raise ValueError(f"SHA256 mismatch: {ckpt_p}")
                mod.load_state_dict(_extract_state_dict(ckpt_p), strict=True)
                results["checkpoints_checked"] += 1
                print(f"[preflight] verified {rel} ({results['checkpoints_checked']}/29)", file=sys.stderr, flush=True)

        mod = mod.to(dev).eval()
        mod.reset_states()
        entry = {"arch": arch_type}
        if device_str == "cpu" and fam == "evif":
            entry["forward_skipped_cpu"] = "upstream evif_arch.py MI_Minimization_reg uses torch.cuda.FloatTensor"
            print(f"[preflight] skipped CPU forward for {fam} (requires CUDA)", file=sys.stderr, flush=True)
        else:
            with torch.no_grad():
                out = mod(blur, evt, hist, prev)
                for k in ("fused_img", "sharp_inf_img", "evt_rec_img"):
                    if not torch.isfinite(out[k]).all():
                        raise FloatingPointError(f"Non-finite {k} in {fam}")
            print(f"[preflight] forward ok: {fam}", file=sys.stderr, flush=True)
            if run_flops:
                pf = summarize_model_params_and_flops(mod, (blur, evt, hist, prev))
                if pf["unhandled_heavy_ops"]:
                    raise RuntimeError(f"Unhandled heavy ops in {fam}: {pf['unhandled_heavy_ops']}")
                entry.update(
                    active_total_params=pf["params"]["active_total_params"],
                    active_fusion_params=pf["params"]["active_fusion_params"],
                    inference_essential_gflops=pf["flops"]["inference_essential_gflops"],
                    total_forward_gflops=pf["flops"]["total_forward_gflops"],
                )
        results["models"][fam] = entry
        del mod
        if device_str == "cuda":
            torch.cuda.empty_cache()

    # Instantiate sensitivity architecture wrapper once to confirm clean resolution.
    sens_cfg = json.loads((REPO_ROOT / "configs" / "task3" / "sensitivity" / "tau_0.01.json").read_text())
    sens_mod = getattr(arch3, sens_cfg["arch"]["type"])(**copy.deepcopy(sens_cfg["arch"]["args"]))
    results["models"]["sensitivity_wrapper"] = type(sens_mod).__name__
    del sens_mod

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Directory holding stage{1,2,3} checkpoints to verify SHA256 + strict=True load.")
    parser.add_argument("--splits-dir", type=Path, default=None, help="Optional materialized splits_local directory to verify HDF5 index cache.")
    parser.add_argument("--skip-flops", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    if args.splits_dir is not None:
        check_splits_and_hdf5(args.splits_dir)
    res = check_models_and_checkpoints(
        device_str=args.device,
        checkpoints_dir=args.checkpoints_dir,
        run_flops=not args.skip_flops,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
