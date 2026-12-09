"""Merge disjoint VIFB frame CSVs; reject missing, duplicate, or mixed manifests."""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from compute_metrics import append_or_replace_row
from vifb_metrics import METRICS, METRIC_PROTOCOL


def merge(paths, manifest, output_csv, frame_csv):
    frames = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    h = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    for key in ('method', 'split', 'metric_protocol', 'sample_manifest_sha256', 'shard_count', 'reference_list_sha256', 'fused_checkpoint_sha256'):
        if frames[key].nunique(dropna=False) != 1:
            raise ValueError('Mixed shard metadata: '+key)
    if frames['metric_protocol'].iloc[0] != METRIC_PROTOCOL or frames['sample_manifest_sha256'].iloc[0] != h:
        raise ValueError('Protocol/manifest mismatch')
    expected = [int(x) for x in Path(manifest).read_text().split()]
    if len(expected) != len(set(expected)) or frames.frame_index.duplicated().any() or set(frames.frame_index) != set(expected):
        raise ValueError('Missing or duplicate frame identities')
    if not np.isfinite(frames[list(METRICS)].to_numpy()).all():
        raise ValueError('Nonfinite metrics')
    frames = frames.sort_values('frame_index')
    frames.to_csv(frame_csv, index=False)
    metadata = dict(reference_list_sha256=frames['reference_list_sha256'].iloc[0],fused_checkpoint_sha256=frames['fused_checkpoint_sha256'].iloc[0],sample_count=len(frames), sample_manifest=str(Path(manifest).resolve()),
                    sample_manifest_sha256=h, shard_count=1, shard_index=0, merged_from_shards=len(paths))
    append_or_replace_row(Path(output_csv), frames.method.iloc[0], frames.split.iloc[0],
                          {m: float(frames[m].mean()) for m in METRICS}, metadata)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--frames', nargs='+', required=True)
    p.add_argument('--manifest', required=True);p.add_argument('--output_csv', required=True);p.add_argument('--frame_csv', required=True)
    a=p.parse_args();merge(a.frames,a.manifest,a.output_csv,a.frame_csv)
