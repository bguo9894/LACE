"""Raw-map reliability diagnostics. Scores are gates, not calibrated probabilities."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr


def effective_mask(before, after):
    delta = (after-before).abs()
    return delta.reshape(-1, *delta.shape[-2:]).amax(0) > 0


def map_score(raw, mask):
    raw=np.asarray(raw,dtype=np.float64).ravel();mask=np.asarray(mask,dtype=bool).ravel()
    n=int(mask.sum());m=len(mask)-n
    row=dict(pixels=len(mask),corrupted_pixels=n,reliability_mean=float(raw.mean()),
             reliability_corrupt_mean=float(raw[mask].mean()) if n else None,
             reliability_clean_mean=float(raw[~mask].mean()) if m else None,
             auroc=None,spearman=None,regional_metrics_valid=bool(n and m))
    if n and m:
        # Corrupted regions should have LOWER reliability; handle ties exactly.
        rank=rankdata(-raw,method='average');row['auroc']=float((rank[mask].sum()-n*(n+1)/2)/(n*m))
        corr=spearmanr(-raw,mask.astype(float)).statistic
        row['spearman']=float(corr) if np.isfinite(corr) else None
    return row


def save_raw(path, output, event_mask, ir_mask, metadata):
    arrays=dict(event_effective_mask=event_mask.cpu().numpy(),ir_effective_mask=ir_mask.cpu().numpy())
    rows=[]
    for key in ['reliability_evt','reliability_ir','meet_feats','join_feats','evidence_evt','evidence_ir','attention_evt','attention_ir']:
        for level,t in enumerate(output.get(key,[])):
            arrays[key+'_level%d'%level]=t.detach().float().cpu().numpy()
            if key.startswith('reliability_'):
                mask=event_mask if key.endswith('evt') else ir_mask
                # Max-pool the actual changed-input mask to map resolution; no assumed RF calibration.
                reduced=F.adaptive_max_pool2d(mask[None,None].float(),t.shape[-2:]).squeeze().cpu().numpy().astype(bool)
                r=t.detach().float().mean((0,1)).cpu().numpy()
                rows.append(dict(key=key,level=level,**map_score(r,reduced)))
    if path is not None:
        np.savez_compressed(path,**arrays)
    return dict(**metadata,scales=rows,mask_semantics='actual changed input entries collapsed over time/channels; max-pooled to map grid; not propagated receptive-field ground truth',reliability_is_calibrated_probability=False)
