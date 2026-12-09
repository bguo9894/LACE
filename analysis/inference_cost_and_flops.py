"""Measure RTX 5090 native FP32/B1 latency, VRAM, active parameters, and operator-aware FLOPs on epoch-80 models."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import sys
import time

import pandas as pd
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PKG_ROOT / "task3"
ANALYSIS_DIR = Path(__file__).resolve().parent
for p in (str(RUNTIME_ROOT), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import model.model as architecture
from flops_counter import summarize_model_params_and_flops
from _checkpoint_utils import DEFAULT_CHECKPOINTS_DIR, DEFAULT_RUN_ROOT, resolve_final_checkpoint
from evaluate import normalize_ir
from utils.protocol import PRIMARY_EPOCH, PROTOCOL_ID, is_primary_checkpoint
from utils.safe_training import EpochBatchSampler, EpochH5Dataset, canonical_state, make_loader, read_checkpoint, shutdown_loader, strict_load

DEFAULT_MODELS = (
    "evif",
    "lace",
    "concat",
    "spatial_gate",
    "attention",
    "no_reliability",
    "no_meet",
    "no_join",
)
INPUT_KEYS = ("blurry_frame", "blurry_events", "history_events", "prev_history_events")


def _load_fixed_dev_inputs(cfg, num_inputs):
    seed = int(cfg["safe_training"]["seed"])
    ds = EpochH5Dataset(cfg["valid_data_loader"]["args"], seed, validation=True)
    num = min(num_inputs, len(ds))
    ds.samples = ds.samples[:num]
    loader_args = copy.deepcopy(cfg["valid_data_loader"]["args"])
    loader_args["num_workers"] = 0
    sampler = EpochBatchSampler(len(ds), 1, seed, False)
    sampler.configure(0, 0)
    loader = make_loader(ds, loader_args, sampler)
    batches = []
    try:
        for item in loader:
            xs = (
                normalize_ir(item["blurry_frame"].cuda(non_blocking=True)),
                *(item[k].cuda(non_blocking=True) for k in INPUT_KEYS[1:]),
            )
            batches.append((item["sample_id"][0], xs))
    finally:
        shutdown_loader(loader)
        ds.close()
    return batches


def benchmark_model(method_name, ckpt_path, cfg_path, batches, warmup, repeats, allow_unhandled=False):
    cfg = json.loads(cfg_path.read_text())
    cp = read_checkpoint(ckpt_path)
    original = cp["config"].config if hasattr(cp["config"], "config") else cp["config"]
    if not is_primary_checkpoint(cfg, original, cp["progress"]):
        raise ValueError(f"Expected epoch-{PRIMARY_EPOCH} checkpoint for {method_name}: {ckpt_path}")

    model = getattr(architecture, cfg["arch"]["type"])(**copy.deepcopy(cfg["arch"]["args"]))
    strict_load(model, canonical_state(cp))
    from utils.mi_guard import attach
    attach(model)
    model.cuda().eval().requires_grad_(False)

    _, first_xs = batches[0]
    pf = summarize_model_params_and_flops(model, first_xs)
    if pf["unhandled_heavy_ops"] and not allow_unhandled:
        raise RuntimeError(f"Unhandled heavy ops in FLOPs audit for {method_name}: {pf['unhandled_heavy_ops']}")

    with torch.no_grad():
        for idx in range(warmup):
            _, xs = batches[idx % len(batches)]
            model.reset_states()
            _ = model(*xs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        cuda_ms = []
        wall_ms = []
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        total_iters = repeats * len(batches)
        for idx in range(total_iters):
            _, xs = batches[idx % len(batches)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start_ev.record()
            model.reset_states()
            _ = model(*xs)
            end_ev.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            cuda_ms.append(float(start_ev.elapsed_time(end_ev)))
            wall_ms.append((t1 - t0) * 1000.0)

    peak_mem_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    del model
    torch.cuda.empty_cache()

    sorted_cuda = sorted(cuda_ms)
    p90_idx = min(len(sorted_cuda) - 1, int(round(0.90 * (len(sorted_cuda) - 1))))
    return {
        "protocol": PROTOCOL_ID,
        "method": method_name,
        "arch": pf["arch"],
        "gpu": torch.cuda.get_device_name(0),
        "precision": "fp32_tf32_off_batch1",
        "num_inputs": len(batches),
        "input_shape": list(first_xs[0].shape),
        "sample_ids": [sid for sid, _ in batches],
        "warmup": warmup,
        "repeats_per_input": repeats,
        "cuda_mean_ms": round(statistics.mean(cuda_ms), 4),
        "cuda_median_ms": round(statistics.median(cuda_ms), 4),
        "cuda_p90_ms": round(sorted_cuda[p90_idx], 4),
        "wall_mean_ms": round(statistics.mean(wall_ms), 4),
        "peak_memory_mib": round(peak_mem_mib, 2),
        **pf["params"],
        **pf["flops"],
        "unhandled_heavy_ops": pf["unhandled_heavy_ops"],
    }


def _render_md(df):
    cols = [
        "method",
        "active_total_params",
        "active_fusion_params",
        "shared_enc_dec_align_params",
        "fusion_operator_params",
        "evif_mi_loss_only_params",
        "inference_essential_gflops",
        "total_forward_gflops",
        "fusion_operator_gflops",
        "cuda_median_ms",
        "cuda_mean_ms",
        "peak_memory_mib",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS_DIR)
    parser.add_argument("--configs-dir", type=Path, default=PKG_ROOT / "configs_local" / "task3" / "development")
    parser.add_argument("--package-root", type=Path, default=PKG_ROOT)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inputs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-unhandled", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for inference_cost_and_flops.py")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    pkg_root = args.package_root.resolve()
    configs_dir = args.configs_dir.resolve()
    run_root = (args.run_root or DEFAULT_RUN_ROOT).resolve()
    out_dir = args.output_dir or (run_root / "analysis" / "inference_cost")
    out_dir.mkdir(parents=True, exist_ok=True)

    first_cfg = json.loads((configs_dir / f"{args.models[0]}_seed{args.seed}.json").read_text())
    batches = _load_fixed_dev_inputs(first_cfg, args.num_inputs)

    records = []
    for fam in args.models:
        job_name = f"{fam}_seed{args.seed}"
        cfg_path = configs_dir / f"{job_name}.json"
        ckpt_path = resolve_final_checkpoint(
            run_root,
            job_name,
            primary_epoch=PRIMARY_EPOCH,
            checkpoints_dir=args.checkpoints_dir,
        )
        if ckpt_path is None:
            raise FileNotFoundError(f"Missing epoch-{PRIMARY_EPOCH} checkpoint for {job_name} under {run_root} or {args.checkpoints_dir}")
        rec = benchmark_model(
            method_name=job_name,
            ckpt_path=ckpt_path,
            cfg_path=cfg_path,
            batches=batches,
            warmup=args.warmup,
            repeats=args.repeats,
            allow_unhandled=args.allow_unhandled,
        )
        records.append(rec)
        print(
            f"[COST] {job_name}: inf_gflops={rec['inference_essential_gflops']:.3f} "
            f"total_gflops={rec['total_forward_gflops']:.3f} "
            f"med_ms={rec['cuda_median_ms']:.2f} mem={rec['peak_memory_mib']:.1f}MiB",
            flush=True,
        )

    (out_dir / "inference_cost_and_flops.json").write_text(json.dumps(records, indent=2) + "\n")
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "inference_cost_and_flops.csv", index=False)
    (out_dir / "inference_cost_and_flops.md").write_text(_render_md(df))


if __name__ == "__main__":
    main()
