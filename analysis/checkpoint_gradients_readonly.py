"""Strictly read-only SeaFusion vs. lattice gradient audit across epochs 1, 20, 40, 80 and 3 seeds."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import pandas as pd
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PKG_ROOT / "task3"
ANALYSIS_DIR = Path(__file__).resolve().parent
for p in (str(RUNTIME_ROOT), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import model.loss as losses
import model.model as architecture
from _checkpoint_utils import DEFAULT_RUN_ROOT, _matching_job_run_dirs
from evaluate import normalize_ir
from utils.protocol import PROTOCOL_ID
from utils.eval_manifest import load_frame_manifest
from utils.safe_training import (
    EpochBatchSampler,
    EpochH5Dataset,
    canonical_state,
    make_loader,
    read_checkpoint,
    sha_file,
    shutdown_loader,
    state_digest,
    strict_load,
)

PARAM_GROUPS = (
    "evidence_heads",
    "reliability_heads",
    "merge_blocks",
    "shared_enc_dec",
    "all_fusion_trainable",
)
INPUT_KEYS = ("blurry_frame", "blurry_events", "history_events", "prev_history_events")


def _resolve_epoch_checkpoint(run_root, job_name, epoch):
    formal_dir = Path(run_root) / "formal"
    candidates = []
    for rdir in _matching_job_run_dirs(formal_dir, job_name):
        ckpt = rdir / "models" / job_name / "run" / f"checkpoint-epoch{epoch}.pth"
        if ckpt.is_file():
            candidates.append(ckpt)
    if not candidates:
        raise FileNotFoundError(f"Missing checkpoint-epoch{epoch}.pth for {job_name} under {formal_dir}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _group_trainable_params(model):
    fusion_ids = {id(p) for mod in model.fusion_trainable_modules() for p in mod.parameters()}
    groups = {k: [] for k in PARAM_GROUPS}
    for name, param in model.named_parameters():
        is_fusion = id(param) in fusion_ids
        param.requires_grad_(is_fusion)
        if not is_fusion:
            continue
        groups["all_fusion_trainable"].append(param)
        if ".inf_evidence." in name or ".vis_evidence." in name:
            groups["evidence_heads"].append(param)
        elif ".reliability." in name:
            groups["reliability_heads"].append(param)
        elif ".merge." in name:
            groups["merge_blocks"].append(param)
        elif name.startswith(("fusion_enc_vis.", "fusion_enc_inf.", "align_dws_conv_inf.", "align_dws_conv_vis.", "fusion_dec.")):
            groups["shared_enc_dec"].append(param)
    return groups


def _grad_stats(grads_sea, grads_lat):
    sq_sea = 0.0
    sq_lat = 0.0
    dot = 0.0
    for gs, gl in zip(grads_sea, grads_lat):
        if gs is not None:
            g_s = gs.detach().double()
            sq_sea += float(torch.sum(g_s * g_s).item())
        if gl is not None:
            g_l = gl.detach().double()
            sq_lat += float(torch.sum(g_l * g_l).item())
        if gs is not None and gl is not None:
            dot += float(torch.sum(gs.detach().double() * gl.detach().double()).item())
    norm_sea = math.sqrt(sq_sea)
    norm_lat = math.sqrt(sq_lat)
    ratio = norm_lat / norm_sea if norm_sea > 1e-12 else float("nan")
    cos_sim = dot / (norm_sea * norm_lat) if (norm_sea > 1e-12 and norm_lat > 1e-12) else float("nan")
    return norm_sea, norm_lat, ratio, cos_sim


def _default_run_root(explicit):
    if explicit:
        return Path(explicit)
    return DEFAULT_RUN_ROOT


def _default_output_dir(run_root, seeds, explicit):
    if explicit:
        return Path(explicit)
    run_root = Path(run_root)
    if len(seeds) == 1:
        return run_root / "analysis" / f"gradients_seed{int(seeds[0])}"
    return run_root / "analysis" / "gradients"


def _normalize_manifest_path(manifest_path):
    if manifest_path is None:
        return None
    text = str(manifest_path).strip()
    if not text or text.lower() == "none":
        return None
    return Path(text)


def _select_dev_indices(dataset_size, num_frames, manifest_path):
    norm_manifest = _normalize_manifest_path(manifest_path)
    if norm_manifest is not None:
        return load_frame_manifest(norm_manifest, dataset_size)
    limit = min(int(num_frames), int(dataset_size)) if num_frames is not None else int(dataset_size)
    return list(range(max(0, limit)))


def _load_fixed_batches(cfg, num_frames, manifest_path=None):
    seed = int(cfg["safe_training"]["seed"])
    ds = EpochH5Dataset(cfg["valid_data_loader"]["args"], seed, validation=True)
    loader = None
    items = []
    try:
        frame_indices = _select_dev_indices(len(ds), num_frames, manifest_path)
        ds.samples = [ds.samples[i] for i in frame_indices]
        loader_args = copy.deepcopy(cfg["valid_data_loader"]["args"])
        loader_args["num_workers"] = 0
        sampler = EpochBatchSampler(len(ds), 1, seed, False)
        sampler.configure(0, 0)
        loader = make_loader(ds, loader_args, sampler)
        for item in loader:
            items.append(
                (
                    item["sample_id"][0],
                    tuple(item[k].float().cuda(non_blocking=True) for k in INPUT_KEYS),
                )
            )
    finally:
        if loader is not None:
            shutdown_loader(loader)
        ds.close()
    return items, frame_indices


def audit_checkpoint(method_name, seed, epoch, ckpt_path, cfg_path, dev_batches):
    cfg = json.loads(cfg_path.read_text())
    cp = read_checkpoint(ckpt_path)
    state = canonical_state(cp)
    ckpt_sha = sha_file(ckpt_path)

    model = getattr(architecture, cfg["arch"]["type"])(**copy.deepcopy(cfg["arch"]["args"]))
    strict_load(model, state)
    from utils.mi_guard import attach
    attach(model)

    # Keep eval() so BatchNorm buffers never mutate while computing autograd gradients.
    model.cuda().eval()
    before_digest = state_digest({k: v.cpu() for k, v in model.state_dict().items()})
    groups = _group_trainable_params(model)
    all_params = groups["all_fusion_trainable"]
    param_to_idx = {id(p): idx for idx, p in enumerate(all_params)}

    sea_fn = losses.seafusion_loss(**cfg["loss_ftns"]["seafusion_loss"])
    lat_fn = losses.lattice_regularization_loss(**cfg["loss_ftns"]["lattice_regularization_loss"])

    frame_rows = []
    for f_idx, (sample_id, xs) in enumerate(dev_batches):
        xs_norm = (normalize_ir(xs[0]), xs[1], xs[2], xs[3])
        model.reset_states()
        pred = model(*xs_norm)
        loss_sea = sea_fn(pred["evt_rec_img"], pred["sharp_inf_img"], pred["fused_img"])
        loss_lat = lat_fn(pred["lattice_loss"])

        grads_sea = torch.autograd.grad(loss_sea, all_params, retain_graph=True, allow_unused=True)
        grads_lat = torch.autograd.grad(loss_lat, all_params, retain_graph=False, allow_unused=True)

        for gname in PARAM_GROUPS:
            idxs = [param_to_idx[id(p)] for p in groups[gname]]
            n_sea, n_lat, ratio, cos_sim = _grad_stats([grads_sea[i] for i in idxs], [grads_lat[i] for i in idxs])
            frame_rows.append(
                {
                    "protocol": PROTOCOL_ID,
                    "method": method_name,
                    "seed": int(seed),
                    "epoch": int(epoch),
                    "frame_order": int(f_idx),
                    "sample_id": sample_id,
                    "param_group": gname,
                    "grad_sea_norm": n_sea,
                    "grad_lat_norm": n_lat,
                    "grad_ratio_lat_over_sea": ratio,
                    "grad_cosine_sim": cos_sim,
                    "loss_sea": float(loss_sea.detach().item()),
                    "loss_lat_weighted": float(loss_lat.detach().item()),
                    "checkpoint_sha256": ckpt_sha,
                    "model_unchanged": True,
                }
            )

    after_digest = state_digest({k: v.cpu() for k, v in model.state_dict().items()})
    model_unchanged = (before_digest == after_digest) and (sha_file(ckpt_path) == ckpt_sha)
    if not model_unchanged:
        raise RuntimeError(f"State mutation detected during read-only gradient audit: {ckpt_path}")

    del model
    torch.cuda.empty_cache()

    for r in frame_rows:
        r["model_unchanged"] = model_unchanged

    df_f = pd.DataFrame(frame_rows)
    summary_rows = []
    for gname, sub in df_f.groupby("param_group", sort=False):
        summary_rows.append(
            {
                "protocol": PROTOCOL_ID,
                "method": method_name,
                "seed": int(seed),
                "epoch": int(epoch),
                "param_group": gname,
                "num_frames": int(len(sub)),
                "grad_sea_norm": float(sub["grad_sea_norm"].mean()),
                "grad_lat_norm": float(sub["grad_lat_norm"].mean()),
                "grad_ratio_lat_over_sea": float(sub["grad_ratio_lat_over_sea"].mean()),
                "grad_cosine_sim": float(sub["grad_cosine_sim"].mean()),
                "loss_sea": float(sub["loss_sea"].mean()),
                "loss_lat_weighted": float(sub["loss_lat_weighted"].mean()),
                "checkpoint_sha256": ckpt_sha,
                "model_unchanged": model_unchanged,
            }
        )
    return frame_rows, summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--configs-dir", type=Path, default=PKG_ROOT / "configs_local" / "task3" / "development")
    parser.add_argument("--package-root", type=Path, default=PKG_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", nargs="+", type=int, default=[1, 20, 40, 80])
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument(
        "--manifest",
        default=str(PKG_ROOT / "data" / "manifests" / "gradient_development8_seed123.txt"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for checkpoint_gradients_readonly.py")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    configs_dir = args.configs_dir.resolve()
    run_root = _default_run_root(args.run_root).resolve()
    out_dir = _default_output_dir(run_root, args.seeds, args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _normalize_manifest_path(args.manifest)

    first_cfg = json.loads((configs_dir / f"lace_seed{args.seeds[0]}.json").read_text())
    dev_batches, frame_indices = _load_fixed_batches(first_cfg, args.num_frames, manifest_path=manifest_path)

    all_frames = []
    all_summaries = []
    for seed in args.seeds:
        job_name = f"lace_seed{seed}"
        cfg_path = configs_dir / f"{job_name}.json"
        for epoch in args.epochs:
            ckpt_path = _resolve_epoch_checkpoint(run_root, job_name, epoch)
            frows, srows = audit_checkpoint(job_name, seed, epoch, ckpt_path, cfg_path, dev_batches)
            all_frames.extend(frows)
            all_summaries.extend(srows)
            print(f"[GRAD] {job_name} epoch={epoch}: {len(srows)} groups audited", flush=True)

    pd.DataFrame(all_frames).to_csv(out_dir / "gradient_frames.csv", index=False)
    pd.DataFrame(all_summaries).to_csv(out_dir / "gradient_summary.csv", index=False)
    (out_dir / "gradient_meta.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL_ID,
                "seeds": args.seeds,
                "epochs": args.epochs,
                "num_frames": len(dev_batches),
                "manifest": str(manifest_path.resolve()) if manifest_path is not None else None,
                "manifest_sha256": sha_file(manifest_path) if manifest_path is not None else None,
                "frame_indices": frame_indices,
                "param_groups": list(PARAM_GROUPS),
                "model_unchanged_all": all(r["model_unchanged"] for r in all_summaries),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
