#!/usr/bin/env python3
"""Download and verify released LACE checkpoints from Hugging Face Hub."""
import argparse
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHA_FILE = REPO_ROOT / "checkpoints" / "SHA256SUMS"
DEFAULT_REPO_ID = "bguo9894/LACE"


def load_sha256sums(sha_file=DEFAULT_SHA_FILE):
    entries = []
    for line_no, raw in enumerate(Path(sha_file).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{sha_file}:{line_no}: invalid SHA256SUMS line: {raw!r}")
        entries.append((parts[1], parts[0]))
    return entries


def select_files(entries, group="all", files=None):
    all_paths = [rel for rel, _ in entries]
    if files:
        unknown = [f for f in files if f not in set(all_paths)]
        if unknown:
            raise ValueError(f"Unknown checkpoint path(s) not in SHA256SUMS: {unknown}")
        return list(dict.fromkeys(files))

    if group == "all":
        return all_paths
    if group == "stage1":
        return [p for p in all_paths if p.startswith("stage1/")]
    if group == "stage2":
        return [p for p in all_paths if p.startswith("stage2/")]
    if group == "stage3":
        return [p for p in all_paths if p.startswith("stage3/")]
    if group == "lace":
        return [p for p in all_paths if p.startswith(("stage1/", "stage2/", "stage3/lace_"))]
    if group == "evif":
        return [p for p in all_paths if p.startswith(("stage1/", "stage2/", "stage3/evif_"))]
    if group == "controls":
        return [
            p
            for p in all_paths
            if p.startswith(("stage3/concat_", "stage3/spatial_gate_", "stage3/attention_"))
        ]
    if group == "ablations":
        return [p for p in all_paths if p.startswith("stage3/no_")]
    raise ValueError(f"Unsupported --group: {group}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(out_dir, target_files, checksum_map, allow_missing=False):
    out_dir = Path(out_dir)
    verified = 0
    for rel in target_files:
        local_path = out_dir / rel
        if not local_path.is_file():
            if allow_missing:
                continue
            raise FileNotFoundError(f"Missing checkpoint for SHA-256 verification: {local_path}")
        actual = sha256_file(local_path)
        expected = checksum_map[rel]
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {local_path}: {actual} != {expected}")
        verified += 1
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"Hugging Face model repo id (default: {DEFAULT_REPO_ID}).")
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--group",
        default="all",
        choices=["all", "stage1", "stage2", "stage3", "lace", "evif", "controls", "ablations"],
        help="Checkpoint subset to download/verify.",
    )
    parser.add_argument("--files", nargs="+", default=None, help="Explicit relative paths from checkpoints/SHA256SUMS.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--sha-file", type=Path, default=DEFAULT_SHA_FILE)
    parser.add_argument("--verify", action="store_true", help="Verify SHA-256 digests against checkpoints/SHA256SUMS.")
    parser.add_argument("--verify-only", action="store_true", help="Skip download and verify local files only.")
    parser.add_argument("--allow-missing", action="store_true", help="With --verify-only, ignore missing files.")
    args = parser.parse_args()

    entries = load_sha256sums(args.sha_file)
    checksum_map = dict(entries)
    targets = select_files(entries, group=args.group, files=args.files)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        from huggingface_hub import hf_hub_download

        for idx, rel in enumerate(targets, start=1):
            print(f"[{idx}/{len(targets)}] Downloading {rel} from {args.repo_id}...", flush=True)
            hf_hub_download(
                repo_id=args.repo_id,
                filename=rel,
                revision=args.revision,
                local_dir=str(out_dir),
            )

    if args.verify or args.verify_only:
        count = verify_files(out_dir, targets, checksum_map, allow_missing=args.allow_missing)
        print(f"Verified SHA-256 checksums for {count} file(s) under {out_dir}")


if __name__ == "__main__":
    main()
