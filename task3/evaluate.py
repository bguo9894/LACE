"""Strict checkpoint inference with deterministic data, corruption identity and raw maps."""
import argparse,json,os,sys,copy,hashlib,random
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import cv2
from utils.safe_training import EpochH5Dataset,read_checkpoint,canonical_state,strict_load,sha_file,make_loader,EpochBatchSampler,shutdown_loader
from utils.eval_manifest import load_frame_manifest
from utils.protocol import is_primary_checkpoint
from utils.reliability_analysis import effective_mask,save_raw
from utils.util import torch2cv2
from inference import apply_corruption,_apply_normalized_ir_corruption
import model.model as architecture


def arguments():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--config',required=True)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--corruption',default='clean',choices=['clean','event_dropout','event_noise','hot_pixels','ir_blur','low_light','overexposure'])
    p.add_argument('--corruption_seed',type=int,default=123);p.add_argument('--event_dropout_prob',type=float,default=.3)
    p.add_argument('--event_noise_std',type=float,default=.03);p.add_argument('--hot_pixel_fraction',type=float,default=.003);p.add_argument('--hot_pixel_std',type=float,default=.5)
    p.add_argument('--ir_blur_kernel',type=int,default=7);p.add_argument('--low_light_factor',type=float,default=.35);p.add_argument('--overexposure_quantile',type=float,default=.8)
    p.add_argument('--shard_index',type=int,default=0);p.add_argument('--shard_count',type=int,default=1);p.add_argument('--workers',type=int,choices=[0,2,4]);p.add_argument('--raw_maps',action='store_true');p.add_argument('--reliability_stats',action='store_true')
    return p.parse_args()


def normalize_ir(x):
    # Legacy average blur returns CHW for a single image; preserve its values.
    if x.ndim == 3:x=x.unsqueeze(0)
    if x.ndim != 4:raise ValueError('Expected BCHW or single CHW infrared input')
    return (x-x.amin((1,2,3),keepdim=True))/(x.amax((1,2,3),keepdim=True)-x.amin((1,2,3),keepdim=True)+1e-6)


def main(a):
    cfg=json.loads(Path(a.config).read_text());seed=cfg['safe_training']['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cp=read_checkpoint(a.checkpoint)
    original=cp['config'].config if hasattr(cp['config'],'config') else cp['config']
    for key in ['arch','loss_ftns','name']:
        if cfg[key]!=original[key]:raise ValueError('Inference experiment differs from checkpoint: '+key)
    if seed!=original['safe_training']['seed']:raise ValueError('Training seed mismatch')
    if cp.get('safe_schema')!=1:raise ValueError('New-format checkpoint required')
    is_final=is_primary_checkpoint(cfg,original,cp['progress'])
    ds=EpochH5Dataset(cfg['valid_data_loader']['args'],seed,validation=True)
    audit=json.loads(Path(cfg['safe_training']['split_audit']).read_text());keys=sorted(p['key'] for p in ds.pairs)
    if keys==audit['holdout_keys']:
        if not is_final:
            raise ValueError('Holdout requires the final epoch80 formal checkpoint')
        evaluation_split='holdout'
    elif keys==audit['development_keys']:evaluation_split='development'
    else:raise ValueError('Unaudited evaluation split')
    m=getattr(architecture,cfg['arch']['type'])(**copy.deepcopy(cfg['arch']['args']));strict_load(m,canonical_state(cp));from utils.mi_guard import attach;attach(m);m.cuda().eval().requires_grad_(False)
    if not 0<=a.shard_index<a.shard_count:raise ValueError('Invalid shard')
    indices=load_frame_manifest(Path(a.manifest),len(ds))[a.shard_index::a.shard_count]
    ds.samples=[ds.samples[i] for i in indices]
    loader_args=copy.deepcopy(cfg['valid_data_loader']['args'])
    if a.workers is not None:loader_args['num_workers']=a.workers
    sampler=EpochBatchSampler(len(ds),1,seed,False);sampler.configure(0,0)
    loader=make_loader(ds,loader_args,sampler)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    meta=dict(experiment_name=cfg['name'],training_seed=seed,evaluation_split=evaluation_split,checkpoint_sha256=sha_file(a.checkpoint),manifest_sha256=sha_file(a.manifest),corruption=vars(a),source_references='clean sharp VIS and IR',output_handling='clip[0,1], multiply255 float32, truncate uint8',checkpoint_is_final_paper_result=is_final)
    (out/'protocol.json').write_text(json.dumps(meta,indent=2))
    try:
        with torch.no_grad():
            for i,item in zip(indices,loader):
                xs=[item[k].cuda(non_blocking=True) for k in ['blurry_frame','blurry_events','history_events','prev_history_events']]
                clean=[x.clone() for x in xs];xs=list(apply_corruption(a,i,*xs))
                clean_ir=normalize_ir(clean[0]);xs[0]=_apply_normalized_ir_corruption(a,normalize_ir(xs[0]))
                em=torch.stack([effective_mask(x,y) for x,y in zip(clean[1:],xs[1:])]).any(0);im=effective_mask(clean_ir,xs[0])
                m.reset_states();pred=m(*xs)
                for k in ['fused_img','sharp_inf_img','evt_rec_img']:
                    if not bool(torch.isfinite(pred[k]).all()):raise FloatingPointError(k)
                if not cv2.imwrite(str(out/('frame_%010d_03_fuse.png'%i)),torch2cv2(pred['fused_img'])):raise IOError('PNG write failed')
                if a.raw_maps or a.reliability_stats:
                    raw_path = out/('frame_%010d_raw.npz'%i) if a.raw_maps else None
                    record=save_raw(raw_path,pred,em,im,dict(frame_index=i,sample_id=item['sample_id'][0],corruption=a.corruption,corruption_seed=a.corruption_seed))
                    with (out/'reliability.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
    finally:
        shutdown_loader(loader)
        ds.close()


if __name__=='__main__':main(arguments())
