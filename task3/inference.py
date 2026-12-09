import argparse
import torch
import torch.nn.functional as F
import collections
import numpy as np
from os.path import join
import data_loader.data_loaders as module_data
import model.model as module_arch
import os
import cv2
from tqdm import tqdm

from utils.util import ensure_dir, flow2bgr_np
from data_loader.data_loaders import InferenceDataLoader
from model.model import ColorNet
from utils.util import CropParameters, get_height_width, torch2cv2, \
                       append_timestamp, setup_output_folder, ensure_dir
from utils.timers import CudaTimer
from utils.eval_manifest import load_frame_manifest
from utils.henri_compatible import make_henri_compatible

from parse_config import ConfigParser

from model.loss import psnr_loss

model_info = {}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_ckpt(model, ckpt_path, strict=True):
    ckpt = torch.load(ckpt_path, weights_only=False)
    #config = ckpt['config']
    #write_json(config.config, ckpt_path+'config.json')
    state_dict = ckpt['state_dict']
    state_dict_new = {}
    for k in state_dict.keys():
        v = state_dict[k]
        if 'module.' in k:
            k = k[7:]
        if k.startswith('lattice_fusion_blocks.'):
            k = k.replace('lattice_fusion_blocks.', 'experimental_fusion_blocks.', 1)
        state_dict_new[k] = v
    model.load_state_dict(state_dict_new, strict=strict)
    return model


def _rand_like(tensor, seed):
    generator = torch.Generator(device=tensor.device)
    generator.manual_seed(seed)
    return torch.rand(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator)


def _randn_like(tensor, seed):
    generator = torch.Generator(device=tensor.device)
    generator.manual_seed(seed)
    return torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator)


def _apply_avg_blur(frame, kernel_size):
    if kernel_size <= 1:
        return frame
    if kernel_size % 2 == 0:
        kernel_size += 1
    while frame.dim() < 4:
        frame = frame.unsqueeze(0)
    return F.avg_pool2d(frame, kernel_size=kernel_size, stride=1, padding=kernel_size // 2).squeeze(0)


def apply_corruption(args, index, blur, blurry_events, history_events, prev_history_events):
    # Low-light scaling is applied after per-sample IR normalization so that
    # the normalization does not cancel the intended intensity reduction.
    if args.corruption in {'clean', 'low_light'}:
        return blur, blurry_events, history_events, prev_history_events

    seed = args.corruption_seed + index
    event_tensors = [blurry_events, history_events, prev_history_events]

    if args.corruption == 'event_dropout':
        keep_prob = 1.0 - args.event_dropout_prob
        event_tensors = [
            tensor * (_rand_like(tensor, seed + offset) < keep_prob).float()
            for offset, tensor in enumerate(event_tensors)
        ]
    elif args.corruption == 'event_noise':
        event_tensors = [
            tensor + args.event_noise_std * _randn_like(tensor, seed + offset)
            for offset, tensor in enumerate(event_tensors)
        ]
    elif args.corruption == 'hot_pixels':
        corrupted = []
        for offset, tensor in enumerate(event_tensors):
            pixel_mask = (_rand_like(tensor[..., :1, :, :], seed + offset) < args.hot_pixel_fraction).float()
            values = args.hot_pixel_std * _randn_like(tensor, seed + 100 + offset)
            corrupted.append(tensor + pixel_mask * values)
        event_tensors = corrupted
    elif args.corruption == 'ir_blur':
        blur = _apply_avg_blur(blur, args.ir_blur_kernel)
    elif args.corruption == 'overexposure':
        threshold = torch.quantile(blur.float(), args.overexposure_quantile)
        blur = torch.where(blur > threshold, blur.max(), blur)
    else:
        raise ValueError('Unknown corruption {}'.format(args.corruption))

    return blur, event_tensors[0], event_tensors[1], event_tensors[2]


def _apply_normalized_ir_corruption(args, blur_norm):
    if args.corruption == 'low_light':
        return blur_norm * args.low_light_factor
    return blur_norm


def _to_uint8_map(tensor, size):
    tensor = tensor.detach().float()
    while tensor.dim() > 3:
        tensor = tensor.mean(dim=0)
    if tensor.dim() == 3:
        tensor = tensor.mean(dim=0, keepdim=True)
    tensor = F.interpolate(tensor.unsqueeze(0), size=size, mode='bilinear', align_corners=False)
    array = tensor.squeeze().cpu().numpy()
    array = array - array.min()
    denom = array.max()
    if denom > 1e-8:
        array = array / denom
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def save_lace_maps(output, output_folder, index, image_shape):
    map_specs = [
        ('reliability_evt', '04_rel_evt'),
        ('reliability_ir', '05_rel_ir'),
        ('meet_feats', '06_meet'),
        ('join_feats', '07_join'),
        ('evidence_evt', '08_evidence_evt'),
        ('evidence_ir', '09_evidence_ir'),
    ]
    for key, label in map_specs:
        if key not in output:
            continue
        level_maps = [
            _to_uint8_map(tensor, image_shape).astype(np.float32)
            for tensor in output[key]
        ]
        if not level_maps:
            continue
        image = np.clip(np.mean(level_maps, axis=0), 0, 255).astype(np.uint8)
        fname = 'frame_{:010d}_{}.png'.format(index, label)
        cv2.imwrite(join(output_folder, fname), image)

def legacy_compatibility(args, checkpoint):
    assert not (args.e2vid and args.firenet_legacy)
    if args.e2vid:
        args.legacy_norm = True
        final_activation = 'sigmoid'
    elif args.firenet_legacy:
        args.legacy_norm = True
        final_activation = ''
    else:
        return args, checkpoint
    # Make compatible with Henri saved models
    if not isinstance(checkpoint.get('config', None), ConfigParser) or args.e2vid or args.firenet_legacy:
        checkpoint = make_henri_compatible(checkpoint, final_activation)
    if args.firenet_legacy:
        checkpoint['config']['arch']['type'] = 'FireNet_legacy'
    return args, checkpoint


def load_model(checkpoint):
    config = checkpoint['config']
    state_dict = checkpoint['state_dict']

    try:
        model_info['num_bins'] = config['arch']['args']['unet_kwargs']['num_bins']
    except KeyError:
        model_info['num_bins'] = config['arch']['args']['num_bins']
    logger = config.get_logger('test')

    # build model architecture
    model = config.init_obj('arch', model_arch)
    logger.info(model)
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()
    if args.color:
        model = ColorNet(model)
    for param in model.parameters():
        param.requires_grad = False

    return model


def main(args, config):
    data_loader = config.init_obj('valid_data_loader', module_data)

    height, width = get_height_width(data_loader)

    model_info['input_shape'] = height, width

    model = config.init_obj('arch', module_arch)
    model = load_ckpt(model, config['resume_ckpt_full'], strict=True)
    model = model.to(device)
    model.eval()
    ensure_dir(args.output_folder)
    
    model.reset_states()
    ploss = psnr_loss()
    mean_psnr = 0.0
    count = 0
    if args.frame_indices_file:
        if args.skip_frames != 1:
            raise ValueError("--frame_indices_file requires --skip_frames 1")
        frame_indices = load_frame_manifest(args.frame_indices_file, len(data_loader))
    else:
        frame_indices = range(0, len(data_loader), args.skip_frames)

    for i in frame_indices:
        item = data_loader.dataset[i]
        model.reset_states()
        blur           = item['blurry_frame'].float().to(device).unsqueeze(0)
        blurry_events  = item['blurry_events'].float().to(device).unsqueeze(0)
        history_events = item['history_events'].float().to(device).unsqueeze(0)
        prev_history_events = item['prev_history_events'].float().to(device).unsqueeze(0)
        image          = item['sharp_frame'].float().to(device).unsqueeze(0)
        blur, blurry_events, history_events, prev_history_events = apply_corruption(
            args, i, blur, blurry_events, history_events, prev_history_events
        )

        # normalize input and gt
        min_vals = blur.view(blur.shape[0],-1).min(dim=1, keepdim=True).values
        min_vals = min_vals.unsqueeze(-1).unsqueeze(-1)
        max_vals = blur.view(blur.shape[0],-1).max(dim=1, keepdim=True).values
        max_vals = max_vals.unsqueeze(-1).unsqueeze(-1)
        blur_norm = (blur - min_vals) / (max_vals - min_vals + 1e-6)
        gt_norm = (image - min_vals) / (max_vals - min_vals + 1e-6)
        blur_norm = _apply_normalized_ir_corruption(args, blur_norm)

        with CudaTimer('Inference'):
            with torch.no_grad():
                output = model(blur_norm, blurry_events, history_events, prev_history_events)
        inf_image = output['sharp_inf_img']
        inf_image = torch2cv2(inf_image)
        vis_image = output['evt_rec_img']
        vis_image = torch2cv2(vis_image)
        fuse_image = output['fused_img']
        fuse_image = torch2cv2(fuse_image)
        fname = 'frame_{:010d}_02_inf.png'.format(i)
        cv2.imwrite(join(args.output_folder, fname), inf_image)
        fname = 'frame_{:010d}_01_vis.png'.format(i)
        cv2.imwrite(join(args.output_folder, fname), vis_image)
        fname = 'frame_{:010d}_03_fuse.png'.format(i)
        cv2.imwrite(join(args.output_folder, fname), fuse_image)
        if args.save_lace_maps:
            save_lace_maps(output, args.output_folder, i, fuse_image.shape[:2])
        count += 1
        print(join(args.output_folder, fname))



if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')
    args.add_argument('--limited_memory', default=False, action='store_true',
                      help='prevent "too many open files" error by setting pytorch multiprocessing to "file_system".')
    args.add_argument('--output_folder', default="/tmp/output", type=str,
                        help='where to save outputs to')
    args.add_argument('--skip_frames', default=1, type=int,
                        help='test one frame every [skip_frames] frames in the test set')
    args.add_argument('--frame_indices_file', default=None,
                        help='fixed evaluation manifest with one dataset index per line')
    args.add_argument('--save_lace_maps', default=False, action='store_true',
                        help='save reliability, meet, and join diagnostic maps when the model emits them')
    args.add_argument('--corruption', default='clean',
                      choices=['clean', 'event_dropout', 'event_noise', 'hot_pixels', 'ir_blur', 'low_light', 'overexposure'],
                      help='evaluation-only input corruption')
    args.add_argument('--corruption_seed', default=123, type=int,
                      help='base seed for deterministic corruption masks')
    args.add_argument('--event_dropout_prob', default=0.3, type=float,
                      help='probability of zeroing event voxel entries for event_dropout')
    args.add_argument('--event_noise_std', default=0.03, type=float,
                      help='Gaussian event voxel noise standard deviation for event_noise')
    args.add_argument('--hot_pixel_fraction', default=0.003, type=float,
                      help='spatial hot-pixel fraction for hot_pixels')
    args.add_argument('--hot_pixel_std', default=0.5, type=float,
                      help='hot-pixel noise scale for hot_pixels')
    args.add_argument('--ir_blur_kernel', default=7, type=int,
                      help='average-pooling kernel for ir_blur')
    args.add_argument('--low_light_factor', default=0.35, type=float,
                      help='post-normalization IR input multiplier for low_light')
    args.add_argument('--overexposure_quantile', default=0.8, type=float,
                      help='IR saturation quantile for overexposure')

    # custom cli options to modify configuration from default values given in json file.
    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--lr', '--learning_rate'], type=float, target='optimizer;args;lr'),
        CustomArgs(['--bs', '--batch_size'], type=int, target='data_loader;args;batch_size'),
        CustomArgs(['--rmb', '--reset_monitor_best'], type=bool, target='trainer;reset_monitor_best'),
        CustomArgs(['--vo', '--valid_only'], type=bool, target='trainer;valid_only')
    ]


    if args.parse_args().limited_memory:
        # https://github.com/pytorch/pytorch/issues/11201#issuecomment-421146936
        import torch.multiprocessing
        torch.multiprocessing.set_sharing_strategy('file_system')
    
    config = ConfigParser.from_args(args, options)

    args = args.parse_args()
    if args.device is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device


    main(args,config)
