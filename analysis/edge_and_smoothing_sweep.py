"""E5 Sobel source-edge retention and multi-sigma Gaussian smoothing sweep (pure-CPU core + HDF5/PNG CLI)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PKG_ROOT / "task3"
EVAL_DIR = PKG_ROOT / "evaluation"
for p in (str(RUNTIME_ROOT), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.protocol import PROTOCOL_ID
from utils.eval_manifest import load_frame_manifest
from vifb_metrics import METRICS, METRIC_PROTOCOL, average_gradient, metric_row, to_uint8

DEFAULT_KERNELS = (
    ("none", 0, 0.0),
    ("k3_s0.5", 3, 0.5),
    ("k5_s1.0", 5, 1.0),
    ("k7_s1.5", 7, 1.5),
)


def to_gray_uint8(image):
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def apply_gaussian_smoothing(image_u8, kernel_size, sigma):
    """Apply fixed reflection-padded Gaussian smoothing matching E5 protocol."""
    img = to_gray_uint8(image_u8)
    if int(kernel_size) <= 0 or float(sigma) <= 0.0:
        return img.copy()
    return cv2.GaussianBlur(
        img,
        (int(kernel_size), int(kernel_size)),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def _sobel_magnitude(img_u8):
    f = to_gray_uint8(img_u8).astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return np.hypot(gx, gy)


def compute_sobel_edge_metrics(fused_u8, vis_u8, ir_u8):
    """Compute Sobel gradient strength, edge retention against max(|grad_vis|, |grad_ir|), and AG."""
    gf = _sobel_magnitude(fused_u8)
    gv = _sobel_magnitude(vis_u8)
    gi = _sobel_magnitude(ir_u8)
    g_ref = np.maximum(gv, gi)

    gf_flat = gf.ravel()
    gr_flat = g_ref.ravel()
    if np.std(gf_flat) > 1e-12 and np.std(gr_flat) > 1e-12:
        edge_corr = float(np.corrcoef(gf_flat, gr_flat)[0, 1])
    else:
        edge_corr = float("nan")

    ref_sum = float(np.sum(gr_flat))
    retention = float(np.sum(np.minimum(gf_flat, gr_flat)) / ref_sum) if ref_sum > 1e-12 else float("nan")
    return {
        "ag_sobel_check": float(average_gradient(to_gray_uint8(fused_u8).astype(np.float64))),
        "edge_energy_mean": float(np.mean(gf_flat)),
        "ref_edge_energy_mean": float(np.mean(gr_flat)),
        "edge_retention_ratio": retention,
        "edge_corr": edge_corr,
        "edge_l1": float(np.mean(np.abs(gf_flat - gr_flat))),
    }


def evaluate_smoothing_sweep_frame(
    fused_u8,
    vis_u8,
    ir_u8,
    kernels=DEFAULT_KERNELS,
    compute_vifb=True,
):
    """Evaluate Sobel edge metrics (and optional full 6-metric VIFB) across smoothing kernels."""
    vis = to_gray_uint8(vis_u8)
    ir = to_gray_uint8(ir_u8)
    fused_base = to_gray_uint8(fused_u8)
    results = []
    for variant, ksize, sigma in kernels:
        smoothed = apply_gaussian_smoothing(fused_base, ksize, sigma)
        row = {
            "variant": variant,
            "kernel_size": int(ksize),
            "sigma": float(sigma),
            **compute_sobel_edge_metrics(smoothed, vis, ir),
        }
        if compute_vifb:
            row["metric_protocol"] = METRIC_PROTOCOL
            row.update(metric_row(smoothed, vis, ir))
        results.append(row)
    return results


def _find_frame_image(base_dir, frame_idx, patterns):
    base = Path(base_dir)
    for pat in patterns:
        fname = pat.format(idx=int(frame_idx))
        direct = base / fname
        if direct.is_file():
            return direct
        sharded = sorted(base.glob(f"shard*/{fname}"))
        if sharded:
            return sharded[0]
    raise FileNotFoundError(f"Missing image matching {patterns} for frame {frame_idx} under {base}")


def _parse_labeled_dirs(items):
    parsed = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected label=path entry, got: {raw!r}")
        label, path = raw.split("=", 1)
        parsed.append((label.strip(), Path(path).resolve()))
    return parsed


def summarize_sweep_df(df):
    numeric_cols = [
        c
        for c in df.columns
        if c not in ("protocol", "metric_protocol", "method", "variant", "frame_index", "kernel_size", "sigma")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    rows = []
    for (method, variant), sub in df.groupby(["method", "variant"], sort=False):
        rec = {
            "protocol": PROTOCOL_ID,
            "method": method,
            "variant": variant,
            "kernel_size": int(sub["kernel_size"].iloc[0]),
            "sigma": float(sub["sigma"].iloc[0]),
            "sample_count": int(len(sub)),
        }
        if "metric_protocol" in sub.columns:
            rec["metric_protocol"] = str(sub["metric_protocol"].iloc[0])
        for c in numeric_cols:
            rec[c] = float(sub[c].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused-dirs", nargs="+", required=True, help="List of method=dir entries.")
    parser.add_argument("--manifest", type=Path, required=True, help="Frame indices manifest (4863 or 1000).")
    parser.add_argument("--slice-manifest", type=Path, default=None, help="Optional subset manifest (e.g. holdout1000_seed123.txt).")
    parser.add_argument("--config", type=Path, default=None, help="Optional holdout JSON config for CleanGTReader HDF5 GT.")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Optional PNG GT directory (vis/ir images).")
    parser.add_argument("--no-vifb", action="store_true", help="Compute Sobel edge metrics only without full VIFB metrics.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if (args.config is None) == (args.gt_dir is None):
        parser.error("Specify exactly one of --config (HDF5 GT) or --gt-dir (PNG GT)")

    labeled_dirs = _parse_labeled_dirs(args.fused_dirs)
    gt_reader = None
    if args.config is not None:
        from utils.gt_reader import CleanGTReader

        cfg = json.loads(args.config.read_text())
        gt_reader = CleanGTReader(cfg["valid_data_loader"]["args"])
        dataset_size = len(gt_reader)
    else:
        dataset_size = max([int(x) for x in args.manifest.read_text().split()]) + 1

    frame_ids = load_frame_manifest(args.manifest, dataset_size)
    rows = []

    try:
        for fid in frame_ids:
            if gt_reader is not None:
                item = gt_reader[fid]
                vis_u8 = to_uint8(item["sharp_vis_frame"].numpy())
                ir_u8 = to_uint8(item["sharp_frame"].numpy())
            else:
                vis_path = _find_frame_image(args.gt_dir, fid, ("frame_{idx:010d}_01_vis.png", "vis_{idx:010d}.png"))
                ir_path = _find_frame_image(args.gt_dir, fid, ("frame_{idx:010d}_02_inf.png", "ir_{idx:010d}.png"))
                vis_u8 = cv2.imread(str(vis_path), cv2.IMREAD_GRAYSCALE)
                ir_u8 = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)

            for method, mdir in labeled_dirs:
                fpath = _find_frame_image(mdir, fid, ("frame_{idx:010d}_03_fuse.png", "{idx:010d}.png"))
                fused_u8 = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
                if fused_u8 is None:
                    raise FileNotFoundError(fpath)
                for res in evaluate_smoothing_sweep_frame(
                    fused_u8,
                    vis_u8,
                    ir_u8,
                    kernels=DEFAULT_KERNELS,
                    compute_vifb=(not args.no_vifb),
                ):
                    rows.append({"protocol": PROTOCOL_ID, "method": method, "frame_index": int(fid), **res})
    finally:
        if gt_reader is not None:
            gt_reader.close()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(rows)
    df_all.to_csv(out_dir / "edge_smoothing_frames.csv", index=False)
    sum_all = summarize_sweep_df(df_all)
    sum_all.to_csv(out_dir / "edge_smoothing_summary.csv", index=False)

    if args.slice_manifest is not None:
        slice_ids = set(load_frame_manifest(args.slice_manifest, dataset_size))
        df_slice = df_all[df_all["frame_index"].isin(slice_ids)].copy()
        df_slice.to_csv(out_dir / "edge_smoothing_frames_1000.csv", index=False)
        summarize_sweep_df(df_slice).to_csv(out_dir / "edge_smoothing_summary_1000.csv", index=False)

    (out_dir / "edge_smoothing_meta.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL_ID,
                "methods": [m for m, _ in labeled_dirs],
                "manifest": str(args.manifest),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "frame_count": len(frame_ids),
                "compute_vifb": not args.no_vifb,
                "kernels": DEFAULT_KERNELS,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {len(sum_all)} sweep summary rows -> {out_dir}")


if __name__ == "__main__":
    main()
