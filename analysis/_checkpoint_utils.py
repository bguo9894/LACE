"""Portable checkpoint discovery helpers for analysis scripts."""
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = PKG_ROOT / "runs"
DEFAULT_CHECKPOINTS_DIR = PKG_ROOT / "checkpoints"


def _matching_job_run_dirs(formal_dir, job_name):
    formal_dir = Path(formal_dir)
    if not formal_dir.is_dir():
        return []
    matches = []
    resume_prefix = f"{job_name}_resume_"
    for child in formal_dir.iterdir():
        if child.is_dir() and (child.name == job_name or child.name.startswith(resume_prefix)):
            matches.append(child)
    return sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)


def find_job_checkpoints(run_root, job_name, primary_epoch=80):
    """Return newest (epoch_ckpt, latest_ckpt) under run_root/formal for job_name."""
    formal_dir = Path(run_root) / "formal"
    epoch_ckpts = []
    latest_ckpts = []
    for rdir in _matching_job_run_dirs(formal_dir, job_name):
        run_sub = rdir / "models" / job_name / "run"
        ep = run_sub / f"checkpoint-epoch{primary_epoch}.pth"
        lt = run_sub / "latest.pth"
        if ep.is_file():
            epoch_ckpts.append(ep)
        if lt.is_file():
            latest_ckpts.append(lt)
    epoch_ckpts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    latest_ckpts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return (
        epoch_ckpts[0] if epoch_ckpts else None,
        latest_ckpts[0] if latest_ckpts else None,
    )


def resolve_final_checkpoint(run_root, method_name, primary_epoch=80, checkpoints_dir=None):
    """Resolve finished epoch-80 checkpoint from runs/ or downloaded Hugging Face checkpoints/."""
    run_root = Path(run_root)
    run_root_res = run_root.resolve() if run_root.exists() else run_root
    done_file = run_root / "done" / f"{method_name}.done"
    candidate = None
    if done_file.is_file():
        raw = done_file.read_text().strip()
        if raw:
            candidate = Path(raw)
            if candidate.is_file() and candidate.resolve().is_relative_to(run_root_res):
                return candidate
    epoch_ckpt, _ = find_job_checkpoints(run_root, method_name, primary_epoch=primary_epoch)
    if epoch_ckpt is not None:
        return epoch_ckpt
    if candidate is not None and candidate.is_file():
        return candidate

    search_dirs = []
    if checkpoints_dir is not None:
        search_dirs.append(Path(checkpoints_dir))
    search_dirs.extend([run_root / "checkpoints", DEFAULT_CHECKPOINTS_DIR])
    for base in search_dirs:
        hf_ckpt = base / "stage3" / f"{method_name}_ep{primary_epoch}.pth"
        if hf_ckpt.is_file():
            return hf_ckpt
    return None
