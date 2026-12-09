"""Pure-CPU manifest subset slicer for full-holdout per-frame VIFB CSVs."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK_ROOT = Path(__file__).resolve().parents[1] / "task3"
EVAL_DIR = Path(__file__).resolve().parent
for p in (str(EVAL_DIR), str(TASK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compute_metrics import append_or_replace_row
from utils.eval_manifest import load_frame_manifest
from vifb_metrics import METRICS, METRIC_PROTOCOL


def slice_frames(frames_csv, manifest_path, output_csv, frame_csv):
    frames_csv = Path(frames_csv)
    manifest_path = Path(manifest_path)
    output_csv = Path(output_csv)
    frame_csv = Path(frame_csv)

    df = pd.read_csv(frames_csv)
    if df.empty:
        raise ValueError(f"Empty frame CSV: {frames_csv}")

    required_cols = (
        "method",
        "split",
        "metric_protocol",
        "sample_manifest_sha256",
        "reference_list_sha256",
        "fused_checkpoint_sha256",
        "frame_index",
        *METRICS,
    )
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {frames_csv}: {missing_cols}")

    for key in ("method", "split", "metric_protocol", "sample_manifest_sha256", "reference_list_sha256", "fused_checkpoint_sha256"):
        if df[key].nunique(dropna=False) != 1:
            raise ValueError(f"Mixed metadata in {frames_csv}: {key}")

    if df["metric_protocol"].iloc[0] != METRIC_PROTOCOL:
        raise ValueError(f"Unexpected metric_protocol: {df['metric_protocol'].iloc[0]}")
    if df["frame_index"].duplicated().any():
        raise ValueError(f"Duplicate frame_index values in source CSV: {frames_csv}")

    dataset_size = int(df["dataset_size"].iloc[0]) if "dataset_size" in df.columns else int(df["frame_index"].max()) + 1
    target_ids = load_frame_manifest(manifest_path, dataset_size)
    target_set = set(target_ids)
    present_set = set(int(x) for x in df["frame_index"].tolist())
    missing_ids = sorted(target_set - present_set)
    if missing_ids:
        raise ValueError(f"Missing {len(missing_ids)} manifest frame IDs from {frames_csv}: {missing_ids[:10]}")

    sliced = df[df["frame_index"].isin(target_set)].copy()
    sliced = sliced.sort_values("frame_index").reset_index(drop=True)
    if len(sliced) != len(target_ids):
        raise ValueError(f"Expected {len(target_ids)} sliced rows, got {len(sliced)}")

    metric_vals = sliced[list(METRICS)].to_numpy(dtype=np.float64)
    if not np.isfinite(metric_vals).all():
        raise ValueError(f"Nonfinite metric values in sliced subset from {frames_csv}")

    target_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    source_manifest_sha = str(df["sample_manifest_sha256"].iloc[0])

    sliced["sample_count"] = len(sliced)
    sliced["expected_sample_count"] = len(sliced)
    sliced["sample_manifest"] = str(manifest_path.resolve())
    sliced["sample_manifest_sha256"] = target_sha
    sliced["sliced_from_manifest_sha256"] = source_manifest_sha

    frame_csv.parent.mkdir(parents=True, exist_ok=True)
    sliced.to_csv(frame_csv, index=False)

    means = {m: float(sliced[m].mean()) for m in METRICS}
    metadata = {
        "reference_list_sha256": str(df["reference_list_sha256"].iloc[0]),
        "fused_checkpoint_sha256": str(df["fused_checkpoint_sha256"].iloc[0]),
        "fused_experiment_name": str(df["fused_experiment_name"].iloc[0]) if "fused_experiment_name" in df.columns else "",
        "sample_count": len(sliced),
        "expected_sample_count": len(sliced),
        "sample_manifest": str(manifest_path.resolve()),
        "sample_manifest_sha256": target_sha,
        "sliced_from_manifest_sha256": source_manifest_sha,
        "dataset_size": dataset_size,
        "shard_count": 1,
        "shard_index": 0,
    }
    append_or_replace_row(output_csv, str(df["method"].iloc[0]), str(df["split"].iloc[0]), means, metadata)
    return means, len(sliced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, help="Full-split frames CSV (e.g. frames_4863.csv).")
    parser.add_argument("--manifest", required=True, help="Subset manifest file (e.g. holdout1000_seed123.txt).")
    parser.add_argument("--output_csv", required=True, help="Output summary CSV.")
    parser.add_argument("--frame_csv", required=True, help="Output sliced per-frame CSV.")
    args = parser.parse_args()
    means, count = slice_frames(args.frames, args.manifest, args.output_csv, args.frame_csv)
    print(f"sliced frames: {count}")
    for metric, val in means.items():
        print(f"{metric}: {val:.6f}")


if __name__ == "__main__":
    main()
