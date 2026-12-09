"""Single-pass paired clean vs. corrupt raw reliability analysis with frame & cluster bootstrap CIs."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

PKG_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PKG_ROOT / "task3"

SEVERITY_PRESETS = {
    "event_dropout": [
        ("mild", {"event_dropout_prob": 0.1}),
        ("nominal", {"event_dropout_prob": 0.3}),
        ("strong", {"event_dropout_prob": 0.5}),
    ],
    "event_noise": [
        ("mild", {"event_noise_std": 0.01}),
        ("nominal", {"event_noise_std": 0.03}),
        ("strong", {"event_noise_std": 0.05}),
    ],
    "hot_pixels": [
        ("mild", {"hot_pixel_fraction": 0.001, "hot_pixel_std": 0.5}),
        ("nominal", {"hot_pixel_fraction": 0.003, "hot_pixel_std": 0.5}),
        ("strong", {"hot_pixel_fraction": 0.005, "hot_pixel_std": 0.5}),
    ],
    "ir_blur": [
        ("mild", {"ir_blur_kernel": 3}),
        ("nominal", {"ir_blur_kernel": 7}),
        ("strong", {"ir_blur_kernel": 11}),
    ],
    "low_light": [
        ("mild", {"low_light_factor": 0.7}),
        ("nominal", {"low_light_factor": 0.35}),
        ("strong", {"low_light_factor": 0.15}),
    ],
    "overexposure": [
        ("mild", {"overexposure_quantile": 0.9}),
        ("nominal", {"overexposure_quantile": 0.8}),
        ("strong", {"overexposure_quantile": 0.65}),
    ],
}


def _exact_auroc(scores, labels):
    """Exact rank-based AUROC; returns NaN on degenerate single-class or constant predictions."""
    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    valid = np.isfinite(s)
    if not valid.all():
        y, s = y[valid], s[valid]
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u_stat = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return u_stat / float(n_pos * n_neg)


def _safe_spearman(scores, labels):
    y = np.asarray(labels, dtype=np.float64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size < 2 or np.ptp(y) == 0.0 or np.ptp(s) == 0.0:
        return float("nan")
    res = spearmanr(s, y)
    val = float(getattr(res, "statistic", res[0]))
    return val if np.isfinite(val) else float("nan")


def compute_paired_scale_metrics(r_clean, r_corrupt, mask, floor=0.7):
    """
    Compute exact paired spatial reliability statistics for one modality/scale map.

    Higher `-r_corrupt` and `r_clean - r_corrupt` indicate stronger suppression on corrupted regions;
    `delta_r = mean(r_corrupt - r_clean)` and `did = mean(delta_r | mask) - mean(delta_r | ~mask)`.
    """
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if rc.shape != rk.shape or rc.shape != m.shape:
        raise ValueError(f"Shape mismatch: clean={rc.shape}, corrupt={rk.shape}, mask={m.shape}")

    diff = rk - rc
    affected_any = bool(np.any(m))
    unaffected_any = bool(np.any(~m))

    mean_aff = float(np.mean(diff[m])) if affected_any else float("nan")
    mean_unaff = float(np.mean(diff[~m])) if unaffected_any else float("nan")
    did = float(mean_aff - mean_unaff) if (affected_any and unaffected_any) else float("nan")

    # Negate r_corrupt / diff so larger values correspond to stronger corruption / mask=1.
    raw_score = -rk.ravel()
    delta_score = -diff.ravel()
    mask_flat = m.ravel()

    return {
        "mean_r_clean": float(np.mean(rc)),
        "mean_r_corrupt": float(np.mean(rk)),
        "delta_r": float(np.mean(diff)),
        "mean_delta_r_affected": mean_aff,
        "mean_delta_r_unaffected": mean_unaff,
        "did": did,
        "raw_auroc": _exact_auroc(raw_score, mask_flat),
        "raw_spearman": _safe_spearman(raw_score, mask_flat),
        "delta_auroc": _exact_auroc(delta_score, mask_flat),
        "delta_spearman": _safe_spearman(delta_score, mask_flat),
        "clean_floor_saturation_frac": float(np.mean(rc <= (floor + 1e-4))),
        "floor_saturation_frac": float(np.mean(rk <= (floor + 1e-4))),
        "affected_frac": float(np.mean(mask_flat)),
    }


def bootstrap_ci(values, cluster_ids=None, n_boot=2000, alpha=0.05, seed=123):
    """
    Compute deterministic (mean, ci_low, ci_high) via frame-level or cluster-level bootstrap.

    Cluster bootstrap resamples sequence clusters with replacement and computes the exact
    cluster-size-weighted mean across sampled observations.
    """
    arr = np.asarray(values, dtype=np.float64)
    if cluster_ids is None:
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return float("nan"), float("nan"), float("nan")
        point = float(np.mean(valid))
        if valid.size == 1:
            return point, point, point
        rng = np.random.default_rng(seed)
        n = valid.size
        boot_means = np.empty(n_boot, dtype=np.float64)
        chunk = min(n_boot, 250)
        for start in range(0, n_boot, chunk):
            bs = min(chunk, n_boot - start)
            idx = rng.integers(0, n, size=(bs, n))
            boot_means[start : start + bs] = valid[idx].mean(axis=1)
        lo = float(np.quantile(boot_means, alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        return point, lo, hi

    cids = np.asarray(cluster_ids)
    if cids.shape[0] != arr.shape[0]:
        raise ValueError("cluster_ids length must match values length")
    mask = np.isfinite(arr)
    arr = arr[mask]
    cids = cids[mask]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(np.mean(arr))
    _, inv = np.unique(cids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    if n_clusters == 1:
        return point, point, point

    c_sums = np.bincount(inv, weights=arr, minlength=n_clusters).astype(np.float64)
    c_counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return point, lo, hi


def summarize_paired_dataframe(df, n_boot=2000, seed=123):
    """Aggregate per-frame paired CSV into per-(method, corruption, severity, modality, scale) CIs."""
    target_cols = [
        "mean_r_clean",
        "mean_r_corrupt",
        "delta_r",
        "mean_delta_r_affected",
        "mean_delta_r_unaffected",
        "did",
        "raw_auroc",
        "raw_spearman",
        "delta_auroc",
        "delta_spearman",
        "floor_saturation_frac",
    ]
    if "clean_floor_saturation_frac" in df.columns:
        target_cols.append("clean_floor_saturation_frac")
    if df.empty:
        return pd.DataFrame()

    if "sequence_key" not in df.columns:
        df = df.copy()
        df["sequence_key"] = df["sample_id"].astype(str).str.split(":").str[0]

    rows = []
    group_cols = ["method", "corruption", "severity", "modality", "scale"]
    for key, sub in df.groupby(group_cols, sort=True):
        method, corruption, severity, modality, scale = key
        rec = {
            "method": method,
            "corruption": corruption,
            "severity": severity,
            "modality": modality,
            "scale": int(scale),
            "n_frames": int(len(sub)),
            "n_sequences": int(sub["sequence_key"].nunique()),
        }
        cids = sub["sequence_key"].to_numpy()
        for idx, col in enumerate(target_cols):
            vals = sub[col].to_numpy(dtype=np.float64)
            mean, flo, fhi = bootstrap_ci(vals, cluster_ids=None, n_boot=n_boot, seed=seed + idx)
            _, clo, chi = bootstrap_ci(vals, cluster_ids=cids, n_boot=n_boot, seed=seed + 100 + idx)
            rec[f"{col}_mean"] = mean
            rec[f"{col}_frame_ci_low"] = flo
            rec[f"{col}_frame_ci_high"] = fhi
            rec[f"{col}_cluster_ci_low"] = clo
            rec[f"{col}_cluster_ci_high"] = chi
        rows.append(rec)
    return pd.DataFrame(rows)


def _make_corruption_args(corruption, seed, overrides):
    ns = argparse.Namespace(
        corruption=corruption,
        corruption_seed=seed,
        event_dropout_prob=0.3,
        event_noise_std=0.03,
        hot_pixel_fraction=0.003,
        hot_pixel_std=0.5,
        ir_blur_kernel=7,
        low_light_factor=0.35,
        overexposure_quantile=0.8,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def _downsample_mask_like(mask_tensor, target_tensor):
    import torch.nn.functional as F

    m = mask_tensor.float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(0)
    elif m.ndim != 4:
        raise ValueError(f"Expected 2D/3D/4D mask tensor, got shape {tuple(mask_tensor.shape)}")
    target_hw = tuple(target_tensor.shape[-2:])
    if tuple(m.shape[-2:]) != target_hw:
        # Match task3/utils/reliability_analysis.py (max-pool changed-input mask to map grid).
        m = F.adaptive_max_pool2d(m, target_hw)
    return m.squeeze(0).squeeze(0).detach().cpu().numpy() > 0.5


def run_gpu_paired(args):
    if str(RUNTIME_ROOT) not in sys.path:
        sys.path.insert(0, str(RUNTIME_ROOT))

    import torch
    import model.model as architecture
    from inference import apply_corruption, _apply_normalized_ir_corruption
    from evaluate import normalize_ir
    from utils.protocol import PRIMARY_EPOCH, PROTOCOL_ID, is_primary_checkpoint
    from utils.eval_manifest import load_frame_manifest
    from utils.reliability_analysis import effective_mask
    from utils.safe_training import (
        EpochBatchSampler,
        EpochH5Dataset,
        canonical_state,
        make_loader,
        read_checkpoint,
        sha_file,
        shutdown_loader,
        strict_load,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for paired_reliability.py GPU mode")

    cfg = json.loads(args.config.read_text())
    seed = int(cfg["safe_training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    cp = read_checkpoint(args.checkpoint)
    original = cp["config"].config if hasattr(cp["config"], "config") else cp["config"]
    if not is_primary_checkpoint(cfg, original, cp["progress"]):
        raise ValueError(f"Expected epoch-{PRIMARY_EPOCH} checkpoint: {args.checkpoint}")

    model = getattr(architecture, cfg["arch"]["type"])(**copy.deepcopy(cfg["arch"]["args"]))
    strict_load(model, canonical_state(cp))
    from utils.mi_guard import attach
    attach(model)
    model.cuda().eval().requires_grad_(False)

    ds_base = EpochH5Dataset(cfg["valid_data_loader"]["args"], seed, validation=True)
    full_len = len(ds_base)
    ds_base.close()

    nominal_ids = load_frame_manifest(args.manifest, full_len)
    severity_ids = load_frame_manifest(args.severity_manifest, full_len) if args.severity_manifest else []
    nominal_set = set(nominal_ids)
    severity_set = set(severity_ids)

    specs = []
    for corr in args.corruptions:
        presets = dict(SEVERITY_PRESETS[corr])
        nominal_target = sorted(nominal_set | severity_set)
        specs.append((corr, "nominal", presets["nominal"], nominal_target))
        if severity_ids:
            for sev_name, sev_kwargs in SEVERITY_PRESETS[corr]:
                if sev_name != "nominal":
                    specs.append((corr, sev_name, sev_kwargs, severity_ids))

    needed_ids = sorted(nominal_set | severity_set)
    ds = EpochH5Dataset(cfg["valid_data_loader"]["args"], seed, validation=True)
    ds.samples = [ds.samples[i] for i in needed_ids]
    loader_args = copy.deepcopy(cfg["valid_data_loader"]["args"])
    loader_args["num_workers"] = args.workers
    sampler = EpochBatchSampler(len(ds), 1, seed, False)
    sampler.configure(0, 0)
    loader = make_loader(ds, loader_args, sampler)

    spec_by_index = {}
    for corr, sev_name, sev_kwargs, frame_ids in specs:
        cargs = _make_corruption_args(corr, args.seed, sev_kwargs)
        for fid in frame_ids:
            spec_by_index.setdefault(fid, []).append((corr, sev_name, cargs))

    method_label = args.method or cfg["name"]
    ckpt_sha = sha_file(args.checkpoint)
    rows = []

    try:
        with torch.no_grad():
            for fid, item in zip(needed_ids, loader):
                sample_id = item["sample_id"][0]
                seq_key = sample_id.split(":")[0]
                clean_xs = [
                    item[k].cuda(non_blocking=True)
                    for k in ("blurry_frame", "blurry_events", "history_events", "prev_history_events")
                ]
                clean_ir_norm = normalize_ir(clean_xs[0])
                clean_inputs = [clean_ir_norm, clean_xs[1], clean_xs[2], clean_xs[3]]
                model.reset_states()
                pred_clean = model(*clean_inputs)

                for corr, sev_name, cargs in spec_by_index.get(fid, []):
                    xs = list(apply_corruption(cargs, fid, *[x.clone() for x in clean_xs]))
                    xs[0] = _apply_normalized_ir_corruption(cargs, normalize_ir(xs[0]))
                    em = torch.stack([effective_mask(x, y) for x, y in zip(clean_xs[1:], xs[1:])]).any(0)
                    im = effective_mask(clean_ir_norm, xs[0])
                    model.reset_states()
                    pred_corrupt = model(*xs)

                    for modality, pred_key, raw_mask in (
                        ("event", "reliability_evt", em),
                        ("ir", "reliability_ir", im),
                    ):
                        clean_maps = pred_clean[pred_key]
                        corr_maps = pred_corrupt[pred_key]
                        for scale_idx, (rc_t, rk_t) in enumerate(zip(clean_maps, corr_maps)):
                            rc_np = rc_t.squeeze(0).squeeze(0).detach().cpu().numpy()
                            rk_np = rk_t.squeeze(0).squeeze(0).detach().cpu().numpy()
                            mask_np = _downsample_mask_like(raw_mask, rk_t)
                            stats = compute_paired_scale_metrics(rc_np, rk_np, mask_np, floor=args.floor)
                            rows.append(
                                {
                                    "protocol": PROTOCOL_ID,
                                    "method": method_label,
                                    "checkpoint_sha256": ckpt_sha,
                                    "frame_index": int(fid),
                                    "sample_id": sample_id,
                                    "sequence_key": seq_key,
                                    "in_severity120": bool(int(fid) in severity_set),
                                    "corruption": corr,
                                    "severity": sev_name,
                                    "modality": modality,
                                    "scale": int(scale_idx),
                                    **stats,
                                }
                            )
    finally:
        shutdown_loader(loader)
        ds.close()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_frames = pd.DataFrame(rows)
    df_frames.to_csv(out_dir / "paired_reliability_frames.csv", index=False)
    df_summary = summarize_paired_dataframe(df_frames, n_boot=args.n_boot, seed=args.seed)
    df_summary.to_csv(out_dir / "paired_reliability_summary.csv", index=False)
    if severity_set and "in_severity120" in df_frames.columns:
        df_sev = df_frames[df_frames["in_severity120"]].copy()
        summarize_paired_dataframe(df_sev, n_boot=args.n_boot, seed=args.seed).to_csv(
            out_dir / "paired_reliability_severity120_summary.csv", index=False
        )
    (out_dir / "paired_reliability_meta.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL_ID,
                "method": method_label,
                "checkpoint_sha256": ckpt_sha,
                "corruptions": args.corruptions,
                "nominal_frames": len(nominal_ids),
                "severity_frames": len(severity_ids),
                "floor": args.floor,
                "mask_downsampling": "adaptive_max_pool2d",
                "n_boot": args.n_boot,
                "seed": args.seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {len(df_frames)} paired frame rows -> {out_dir}")


def run_summarize_only(args):
    frames = [pd.read_csv(p) for p in args.summarize_csvs]
    combined = pd.concat(frames, ignore_index=True)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_dir / "paired_reliability_frames_combined.csv", index=False)
    # Pool across seeds as well as per-seed if requested by assigning common family method when needed.
    summary = summarize_paired_dataframe(combined, n_boot=args.n_boot, seed=args.seed)
    summary.to_csv(out_dir / "paired_reliability_summary_per_method.csv", index=False)
    pooled = combined.copy()
    pooled["method"] = getattr(args, "pooled_label", None) or "lace_pooled"
    pooled_summary = summarize_paired_dataframe(pooled, n_boot=args.n_boot, seed=args.seed)
    pooled_summary.to_csv(out_dir / "paired_reliability_summary_pooled.csv", index=False)
    if "in_severity120" in combined.columns and bool(combined["in_severity120"].any()):
        sev_sub = pooled[pooled["in_severity120"] == True].copy()  # noqa: E712
        summarize_paired_dataframe(sev_sub, n_boot=args.n_boot, seed=args.seed).to_csv(
            out_dir / "paired_reliability_severity120_summary_pooled.csv", index=False
        )
    print(f"Summarized {len(combined)} rows -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--method", default=None)
    parser.add_argument("--pooled-label", default="lace_pooled")
    parser.add_argument("--manifest", type=Path, default=PKG_ROOT / "data/manifests/holdout1000_seed123.txt")
    parser.add_argument("--severity-manifest", type=Path, default=PKG_ROOT / "data/manifests/severity120_seed123.txt")
    parser.add_argument("--corruptions", nargs="+", default=list(SEVERITY_PRESETS.keys()), choices=list(SEVERITY_PRESETS.keys()))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--floor", type=float, default=0.7)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, choices=[0, 2, 4], default=0)
    parser.add_argument("--summarize-csvs", nargs="+", type=Path, default=None, help="Pure-CPU summary mode over per-seed paired frame CSVs.")
    args = parser.parse_args()

    if args.summarize_csvs:
        run_summarize_only(args)
    else:
        if not args.checkpoint or not args.config:
            parser.error("--checkpoint and --config are required unless --summarize-csvs is specified.")
        run_gpu_paired(args)


if __name__ == "__main__":
    main()
