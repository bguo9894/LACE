import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TASK_ROOT = Path(__file__).resolve().parents[1] / "task3"
EVAL_DIR = Path(__file__).resolve().parent
for p in (str(EVAL_DIR), str(TASK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vifb_metrics import METRICS, METRIC_PROTOCOL, metric_row, to_uint8
from utils.eval_manifest import load_frame_manifest


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute VIFB fusion metrics for saved Task 3 inference images."
    )
    parser.add_argument("--config", required=True, help="Task 3 config used for inference.")
    parser.add_argument("--fused_dir", required=True, help="Directory containing frame_*_03_fuse.png.")
    parser.add_argument("--method", required=True, help="Method name for the output CSV row.")
    parser.add_argument("--split", default="smoke", help="Split name for the output CSV row.")
    parser.add_argument(
        "--output_csv",
        default="metric_comparison.csv",
        help="CSV to update or create.",
    )
    parser.add_argument(
        "--frame_csv",
        default=None,
        help="Optional CSV for per-frame metric rows before averaging.",
    )
    parser.add_argument("--skip_frames", type=int, default=1, help="Same skip_frames used for inference.")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional cap for quick checks.")
    parser.add_argument(
        "--frame_indices_file",
        default=None,
        help="Fixed evaluation manifest with one dataset index per line.",
    )
    parser.add_argument("--gt_reader", choices=["auto", "direct", "dataset"], default="auto")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--shard_count", type=int, default=1)
    return parser.parse_args()


def load_fused(fused_dir, index):
    path = fused_dir / f"frame_{index:010d}_03_fuse.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def available_indices(fused_dir):
    pattern = re.compile(r"frame_(\d+)_03_fuse\.png$")
    indices = []
    for path in sorted(fused_dir.glob("frame_*_03_fuse.png")):
        match = pattern.match(path.name)
        if match:
            indices.append(int(match.group(1)))
    return indices


def append_or_replace_row(output_csv, method, split, values, metadata):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        df = pd.read_csv(output_csv)
        if "metric_protocol" not in df.columns:
            df.insert(2, "metric_protocol", "legacy-custom")
    else:
        df = pd.DataFrame(columns=["method", "split", "metric_protocol", *METRICS])

    row = {"method": method, "split": split, "metric_protocol": METRIC_PROTOCOL}
    row.update({metric: values[metric] for metric in METRICS})
    row.update(metadata)
    mask = (df["method"] == method) & (df["split"] == split) if not df.empty else []
    if len(df) and mask.any():
        for key, value in row.items():
            df.loc[mask, key] = value
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(output_csv, index=False, quoting=csv.QUOTE_MINIMAL)


def write_frame_rows(frame_csv, method, split, rows):
    frame_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.insert(0, "metric_protocol", METRIC_PROTOCOL)
    df.insert(0, "split", split)
    df.insert(0, "method", method)
    df.to_csv(frame_csv, index=False, quoting=csv.QUOTE_MINIMAL)


def main():
    args = parse_args()

    import data_loader.data_loaders as module_data

    fused_dir = Path(args.fused_dir)
    output_csv = Path(args.output_csv)
    frame_csv = Path(args.frame_csv) if args.frame_csv else None

    with open(args.config) as f:
        raw_config = json.load(f)
    if raw_config["valid_data_loader"]["args"]["batch_size"] != 1:
        raise ValueError("Metrics require validation batch1")
    reader_mode = args.gt_reader
    if reader_mode == "auto":
        kw = raw_config["valid_data_loader"]["args"].get("dataset_kwargs", {})
        clean = (
            not any(kw.get(k) for k in ["transforms", "noise_kwargs", "hot_pixel_kwargs"])
            and kw.get("crop_size") is None
        )
        reader_mode = (
            "direct"
            if clean and raw_config["valid_data_loader"]["type"] == "HDF5DataLoader"
            else "dataset"
        )
    if reader_mode == "direct":
        from utils.gt_reader import CleanGTReader

        references = CleanGTReader(raw_config["valid_data_loader"]["args"])
        dataset_size = len(references)
    else:
        legacy_args = dict(raw_config["valid_data_loader"]["args"])
        legacy_args.pop("prefetch_factor", None)
        legacy_args.pop("persistent_workers", None)
        data_loader = getattr(module_data, raw_config["valid_data_loader"]["type"])(**legacy_args)
        references = data_loader.dataset
        dataset_size = len(references)
    try:
        if not 0 <= args.shard_index < args.shard_count:
            raise ValueError("Invalid shard")
        if args.shard_count > 1 and (
            ("shard%d" % args.shard_index) not in str(output_csv)
            or frame_csv is None
            or ("shard%d" % args.shard_index) not in str(frame_csv)
        ):
            raise ValueError("Each shard needs its own output CSV named with shardN")

        rows = []
        found_indices = available_indices(fused_dir)
        if not found_indices:
            raise FileNotFoundError(
                f"No frame_*_03_fuse.png files found in {fused_dir}. "
                "Run inference first and pass the same --output_folder as --fused_dir."
            )

        manifest_path = Path(args.frame_indices_file) if args.frame_indices_file else None
        if manifest_path is not None:
            if args.skip_frames != 1:
                raise ValueError("--frame_indices_file requires --skip_frames 1")
            if args.max_frames is not None:
                raise ValueError("--frame_indices_file cannot be combined with --max_frames")
            indices = load_frame_manifest(manifest_path, dataset_size)
            missing = sorted(set(indices[args.shard_index :: args.shard_count]) - set(found_indices))
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} manifest frames are missing from {fused_dir}: {missing[:10]}"
                )
        else:
            expected_indices = set(range(0, dataset_size, args.skip_frames))
            indices = [index for index in found_indices if index in expected_indices]
            if not indices:
                indices = found_indices
            if args.max_frames is not None:
                indices = indices[: args.max_frames]

        all_indices = list(indices)
        indices = all_indices[args.shard_index :: args.shard_count]
        for index in indices:
            item = references[index]
            fused = load_fused(fused_dir, index)
            vis = to_uint8(item["sharp_vis_frame"].numpy())
            ir = to_uint8(item["sharp_frame"].numpy())
            if fused.shape != vis.shape or ir.shape != vis.shape:
                raise ValueError(
                    f"Frame {index} is not aligned: VIS={vis.shape}, IR={ir.shape}, "
                    f"fused={fused.shape}"
                )
            row = metric_row(fused, vis, ir)
            row["frame_index"] = index
            row["fused_file"] = str(fused_dir / f"frame_{index:010d}_03_fuse.png")
            rows.append(row)

        if not rows:
            raise ValueError("No frames were evaluated.")

        values = {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}
        metadata = {
            "sample_count": len(rows),
            "sample_manifest": str(manifest_path.resolve()) if manifest_path else "",
            "sample_manifest_sha256": (
                hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path else ""
            ),
        }
        inference_metadata = (
            json.loads((fused_dir / "protocol.json").read_text())
            if (fused_dir / "protocol.json").is_file()
            else {}
        )
        metadata.update(
            reference_list_sha256=hashlib.sha256(
                Path(raw_config["valid_data_loader"]["args"]["data_file_deblur"]).read_bytes()
            ).hexdigest(),
            fused_checkpoint_sha256=inference_metadata.get("checkpoint_sha256", ""),
            fused_experiment_name=inference_metadata.get("experiment_name", ""),
            dataset_size=dataset_size,
            gt_processing="native-float32-div255-then-VIFB-uint8",
        )
        metadata.update(
            gt_reader=reader_mode,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            expected_sample_count=len(all_indices),
        )
        append_or_replace_row(output_csv, args.method, args.split, values, metadata)
    finally:
        if reader_mode == "direct":
            references.close()
    if frame_csv is not None:
        for row in rows:
            row.update(metadata)
        write_frame_rows(frame_csv, args.method, args.split, rows)

    print("frames:", len(rows))
    print("metric protocol:", METRIC_PROTOCOL)
    for metric in METRICS:
        print(f"{metric}: {values[metric]:.6f}")
    print("updated:", output_csv)
    if frame_csv is not None:
        print("frame rows:", frame_csv)


if __name__ == "__main__":
    main()
