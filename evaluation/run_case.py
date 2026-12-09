"""Run single-shard or multi-shard evaluation, merge shards, slice 1000-frame subset, and optionally clean PNGs."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK3_DIR = ROOT / "task3"
EVAL_DIR = ROOT / "evaluation"
DATA_DIR = ROOT / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"

ROBUSTNESS_FAMILIES = ("evif", "lace", "concat", "spatial_gate", "attention", "no_reliability")
CLEAN_ONLY_FAMILIES = ("no_reg", "no_meet", "no_join")
SEEDS = (0, 1, 2)
DEV_METHODS = (
    "lace_seed0",
    "no_reg_seed0",
    "sensitivity_reliability_floor_0.5_seed0",
    "sensitivity_reliability_floor_0.9_seed0",
    "sensitivity_tau_0.0001_seed0",
    "sensitivity_tau_0.01_seed0",
    "sensitivity_lambda_0.01_seed0",
)
HOLDOUT_CASES = (
    "clean",
    "event_dropout",
    "event_noise",
    "hot_pixels",
    "ir_blur",
    "low_light",
    "overexposure",
)
ALL_CASES = (*HOLDOUT_CASES, "development")


def list_standard_cases():
    cases = []
    for fam in ROBUSTNESS_FAMILIES:
        for s in SEEDS:
            for c in HOLDOUT_CASES:
                cases.append((f"{fam}_seed{s}", c))
    for fam in CLEAN_ONLY_FAMILIES:
        for s in SEEDS:
            cases.append((f"{fam}_seed{s}", "clean"))
    for m in DEV_METHODS:
        cases.append((m, "development"))
    return sorted(cases)


def run(command, dry_run):
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=TASK3_DIR, check=True)


def cleanup_shard_pngs(output_dir, required_outputs):
    for path in required_outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Refusing PNG cleanup because merged/sliced output is missing or empty: {path}")
    removed = 0
    for png in output_dir.glob("shard*/frame_*_03_fuse.png"):
        png.unlink()
        removed += 1
    print(f"Cleaned up {removed} intermediate PNGs in {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List standard 142 camera-ready evaluation (method, case) pairs.")
    parser.add_argument("--method")
    parser.add_argument("--case", choices=ALL_CASES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--config", type=Path, help="Explicit holdout/development config JSON override.")
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=ROOT / "configs_local" / "task3",
        help="Root directory of materialized Task 3 configs (default: configs_local/task3).",
    )
    parser.add_argument("--shard-count", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=None, help="Run only one shard (0..shard_count-1) and skip merge.")
    parser.add_argument("--workers", type=int, choices=[0, 2, 4], default=0)
    parser.add_argument("--merge-only", action="store_true", help="Skip shard inference/metrics and run merge + 1000-slice only.")
    parser.add_argument("--cleanup-png-after-merge", action="store_true", help="Remove shard*/frame_*_03_fuse.png after merge and 1000-slice succeed.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        for method, label in list_standard_cases():
            print(method, label)
        return

    if not args.method or not args.case or not args.output_root:
        parser.error("Requires --method, --case, and --output-root.")
    if not args.merge_only and not args.checkpoint:
        parser.error("--checkpoint is required unless --merge-only is set.")
    if args.shard_count <= 0:
        parser.error("--shard-count must be positive.")
    if args.shard_index is not None:
        if args.merge_only:
            parser.error("--shard-index cannot be combined with --merge-only.")
        if not 0 <= args.shard_index < args.shard_count:
            parser.error(f"--shard-index must be in 0..{args.shard_count - 1}")

    is_dev = args.case == "development"
    split_kind = "development" if is_dev else "holdout"
    manifest = MANIFESTS_DIR / ("development_all1309.txt" if is_dev else "holdout_all.txt")
    slice_manifest = None if is_dev else MANIFESTS_DIR / "holdout1000_seed123.txt"
    total_frames = 1309 if is_dev else 4863
    corruption = "clean" if is_dev else args.case

    config = args.config.resolve() if args.config else (args.configs_dir.resolve() / split_kind / f"{args.method}.json")
    output = args.output_root.resolve() / args.method / args.case

    if not args.dry_run and not args.merge_only:
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible_devices or "," in visible_devices:
            parser.error("Set CUDA_VISIBLE_DEVICES to a single GPU.")
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint missing: {args.checkpoint}")
        if not config.is_file():
            parser.error(f"Config missing (run scripts/prepare_configs.py first or pass --config): {config}")
        if args.shard_index is None:
            output.mkdir(parents=True, exist_ok=False)
        else:
            output.mkdir(parents=True, exist_ok=True)

    target_shards = [args.shard_index] if args.shard_index is not None else list(range(args.shard_count))
    frame_csvs = [str(output / f"frames_shard{s}.csv") for s in range(args.shard_count)]

    if not args.merge_only:
        for shard in target_shards:
            fused = output / f"shard{shard}"
            inference = [
                sys.executable,
                str(TASK3_DIR / "evaluate.py"),
                "--checkpoint",
                str(args.checkpoint.resolve()),
                "--config",
                str(config),
                "--manifest",
                str(manifest),
                "--output",
                str(fused),
                "--corruption",
                corruption,
                "--corruption_seed",
                "123",
                "--shard_index",
                str(shard),
                "--shard_count",
                str(args.shard_count),
                "--workers",
                str(args.workers),
            ]
            run(inference, args.dry_run)
            if not args.dry_run:
                protocol = json.loads((fused / "protocol.json").read_text())
                if not protocol["checkpoint_is_final_paper_result"]:
                    raise ValueError(f"Expected final epoch-80 checkpoint: {args.checkpoint}")

            frames = output / f"frames_shard{shard}.csv"
            metrics = [
                sys.executable,
                str(EVAL_DIR / "compute_metrics.py"),
                "--config",
                str(config),
                "--fused_dir",
                str(fused),
                "--method",
                args.method,
                "--split",
                args.case,
                "--frame_indices_file",
                str(manifest),
                "--output_csv",
                str(output / f"metrics_shard{shard}.csv"),
                "--frame_csv",
                str(frames),
                "--gt_reader",
                "direct",
                "--shard_index",
                str(shard),
                "--shard_count",
                str(args.shard_count),
            ]
            run(metrics, args.dry_run)

    if args.shard_index is not None:
        return

    suffix = "4863" if total_frames == 4863 else str(total_frames)
    full_summary = output / f"summary_{suffix}.csv"
    full_frames = output / f"frames_{suffix}.csv"
    run(
        [
            sys.executable,
            str(EVAL_DIR / "merge_shards.py"),
            "--frames",
            *frame_csvs,
            "--manifest",
            str(manifest),
            "--output_csv",
            str(full_summary),
            "--frame_csv",
            str(full_frames),
        ],
        args.dry_run,
    )

    required_outputs = [full_summary, full_frames]
    if slice_manifest is not None:
        sliced_summary = output / "summary_1000.csv"
        sliced_frames = output / "frames_1000.csv"
        run(
            [
                sys.executable,
                str(EVAL_DIR / "slice_manifest.py"),
                "--frames",
                str(full_frames),
                "--manifest",
                str(slice_manifest),
                "--output_csv",
                str(sliced_summary),
                "--frame_csv",
                str(sliced_frames),
            ],
            args.dry_run,
        )
        required_outputs.extend([sliced_summary, sliced_frames])

    if args.cleanup_png_after_merge and not args.dry_run:
        cleanup_shard_pngs(output, required_outputs)


if __name__ == "__main__":
    main()
