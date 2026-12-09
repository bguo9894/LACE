"""Camera-ready qualitative comparison grid builder with optional ROI inset and delta-R heatmap."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def _find_optional_file(base_dir, fname):
    base = Path(base_dir)
    direct = base / fname
    if direct.is_file():
        return direct
    sharded = sorted(base.glob(f"shard*/{fname}"))
    if sharded:
        return sharded[0]
    return None


def _load_reliability_map(rel_dir, idx, mod_key, rel_layer):
    idx = int(idx)
    rel_layer = int(rel_layer)
    if mod_key == "reliability_evt":
        png_name = f"frame_{idx:010d}_04_rel_evt_l{rel_layer}.png"
    elif mod_key == "reliability_ir":
        png_name = f"frame_{idx:010d}_05_rel_ir_l{rel_layer}.png"
    else:
        raise ValueError(f"Unsupported reliability modality key: {mod_key!r}")

    png_path = _find_optional_file(rel_dir, png_name)
    if png_path is not None:
        img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(png_path)
        return img.astype(np.float64) / 255.0

    npz_path = _find_optional_file(rel_dir, f"frame_{idx:010d}_raw.npz")
    if npz_path is None:
        return None
    npz_key = f"{mod_key}_level{rel_layer}"
    with np.load(npz_path) as data:
        if npz_key not in data:
            return None
        arr = data[npz_key]
    arr = arr.astype(np.float64)
    if arr.ndim > 2:
        arr = arr.mean(axis=tuple(range(arr.ndim - 2)))
    return arr


def _find_image(base_dir, frame_idx, patterns):
    base = Path(base_dir)
    for pat in patterns:
        fname = pat.format(idx=int(frame_idx))
        direct = base / fname
        if direct.is_file():
            return direct
        sharded = sorted(base.glob(f"shard*/{fname}"))
        if sharded:
            return sharded[0]
    raise FileNotFoundError(f"Missing frame {frame_idx} matching {patterns} under {base}")


def _read_bgr(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _add_header(image_bgr, label, height=28):
    w = image_bgr.shape[1]
    bar = np.zeros((height, w, 3), dtype=np.uint8)
    cv2.putText(bar, label, (8, int(height * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, image_bgr])


def _resize_to(image_bgr, target_hw, interp=cv2.INTER_AREA):
    th, tw = target_hw
    if image_bgr.shape[:2] == (th, tw):
        return image_bgr
    return cv2.resize(image_bgr, (tw, th), interpolation=interp)


def _diverging_bgr_heatmap(diff_float, dmax):
    """Map signed float delta in [-dmax, +dmax] to blue (drop) -> white (0) -> red (gain)."""
    norm = np.clip(diff_float / max(float(dmax), 1e-6), -1.0, 1.0)
    bgr = np.empty((*norm.shape, 3), dtype=np.uint8)
    neg = norm < 0.0
    pos = ~neg
    # Negative delta -> blue-cyan; white at 0.
    alpha_n = np.clip(-norm[neg], 0.0, 1.0)
    bgr[neg, 0] = 255
    bgr[neg, 1] = np.clip(np.rint(255.0 * (1.0 - 0.6 * alpha_n)), 0, 255).astype(np.uint8)
    bgr[neg, 2] = np.clip(np.rint(255.0 * (1.0 - alpha_n)), 0, 255).astype(np.uint8)
    # Positive delta -> white -> red.
    alpha_p = np.clip(norm[pos], 0.0, 1.0)
    bgr[pos, 0] = np.clip(np.rint(255.0 * (1.0 - alpha_p)), 0, 255).astype(np.uint8)
    bgr[pos, 1] = np.clip(np.rint(255.0 * (1.0 - alpha_p)), 0, 255).astype(np.uint8)
    bgr[pos, 2] = 255
    return bgr


def _parse_roi(roi_str):
    if not roi_str:
        return None
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected ROI x,y,w,h; got {roi_str!r}")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid ROI width/height: {roi_str!r}")
    return (x, y, w, h)


def _parse_methods(items):
    parsed = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected label=dir; got {item!r}")
        label, folder = item.split("=", 1)
        parsed.append((label.strip(), Path(folder).resolve()))
    return parsed


def build_qualitative_grids(
    methods,
    indices,
    output_dir,
    roi=None,
    clean_rel_dir=None,
    corrupt_rel_dir=None,
    rel_layer=0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for idx in indices:
        raw_cols = []
        base_hw = None
        for label, folder in methods:
            upper = label.upper()
            if upper == "VIS":
                pats = ("frame_{idx:010d}_01_vis.png", "vis_{idx:010d}.png", "frame_{idx:010d}_03_fuse.png", "{idx:010d}.png")
            elif upper == "IR":
                pats = ("frame_{idx:010d}_02_inf.png", "ir_{idx:010d}.png", "frame_{idx:010d}_03_fuse.png", "{idx:010d}.png")
            else:
                pats = ("frame_{idx:010d}_03_fuse.png", "{idx:010d}.png")
            img_path = _find_image(folder, idx, pats)
            img = _read_bgr(img_path)
            if base_hw is None:
                base_hw = img.shape[:2]
            raw_cols.append((label, _resize_to(img, base_hw)))

        if clean_rel_dir is not None and corrupt_rel_dir is not None:
            for mod_label, mod_key in (
                (f"dR_evt_l{rel_layer}", "reliability_evt"),
                (f"dR_ir_l{rel_layer}", "reliability_ir"),
            ):
                rc = _load_reliability_map(clean_rel_dir, idx, mod_key, rel_layer)
                rk = _load_reliability_map(corrupt_rel_dir, idx, mod_key, rel_layer)
                if rc is not None and rk is not None:
                    diff = rk - rc
                    if diff.shape[:2] != base_hw:
                        diff = _resize_to(diff, base_hw, interp=cv2.INTER_NEAREST)
                    dmax = max(float(np.max(np.abs(diff))), 0.05)
                    heat = _diverging_bgr_heatmap(diff, dmax)
                    raw_cols.append((f"{mod_label} (+/-{dmax:.2f})", heat))

        cols = []
        base_h, base_w = base_hw
        for label, img in raw_cols:
            panel = img.copy()
            if roi is not None:
                x, y, w, h = roi
                x0 = max(0, min(base_w - 1, x))
                y0 = max(0, min(base_h - 1, y))
                x1 = max(x0 + 1, min(base_w, x0 + w))
                y1 = max(y0 + 1, min(base_h, y0 + h))
                crop = img[y0:y1, x0:x1]
                cv2.rectangle(panel, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 0), 2)
                zoom_h = max(32, int(round(base_w * (y1 - y0) / max(1, (x1 - x0)))))
                zoom = cv2.resize(crop, (base_w, zoom_h), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(zoom, (0, 0), (base_w - 1, zoom_h - 1), (0, 220, 0), 2)
                panel = np.vstack([panel, zoom])
            cols.append(_add_header(panel, label))

        grid = np.concatenate(cols, axis=1)
        out_path = output_dir / f"frame_{int(idx):010d}_qualitative_grid.png"
        if not cv2.imwrite(str(out_path), grid):
            raise IOError(f"Failed writing qualitative grid: {out_path}")
        written.append(out_path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", required=True, help="Ordered label=dir pairs (e.g. VIS=... EVIF=... LACE=...).")
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--roi", default=None, help="Optional ROI box x,y,w,h for zoomed inset.")
    parser.add_argument("--clean-rel-dir", type=Path, default=None)
    parser.add_argument("--corrupt-rel-dir", type=Path, default=None)
    parser.add_argument("--rel-layer", type=int, default=0)
    args = parser.parse_args()

    paths = build_qualitative_grids(
        methods=_parse_methods(args.methods),
        indices=args.indices,
        output_dir=args.output_dir,
        roi=_parse_roi(args.roi),
        clean_rel_dir=args.clean_rel_dir,
        corrupt_rel_dir=args.corrupt_rel_dir,
        rel_layer=args.rel_layer,
    )
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
