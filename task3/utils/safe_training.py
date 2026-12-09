# -*- coding: utf-8 -*-
"""Reproducible single-GPU training. Native architectures and losses stay unchanged."""
import copy
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

SCHEMA = 1
UPSTREAM = ('model_evt_rec', 'efnet', 'forward_rnn_encoder',
            'backward_rnn_encoder', 'CTCA_evt_rec_evt_deblur')


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, parts)).encode()).digest()[:4], 'little')


def tree(value, fn):
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, dict):
        return {k: tree(v, fn) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tree(v, fn) for v in value)
    return value


def state_digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(str((tuple(v.shape), str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    if set(state) != {'python', 'numpy', 'torch', 'cuda'}:
        raise ValueError('Incomplete RNG state')
    if len(state['cuda']) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError('CUDA RNG topology mismatch; expose the same single GPU')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    path.with_suffix(path.suffix + '.sha256').write_text(sha_file(path) + '\n')


def read_checkpoint(path):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + '.sha256')
    if sidecar.exists() and sidecar.read_text().strip() != sha_file(path):
        raise ValueError('Checkpoint SHA256 mismatch: ' + str(path))
    return torch.load(path, map_location='cpu', weights_only=False)


def canonical_state(checkpoint):
    if 'state_dict' not in checkpoint:
        raise ValueError('Missing state_dict')
    result = {}
    for k, v in checkpoint['state_dict'].items():
        key = k.removeprefix('module.')
        if key in result:
            raise ValueError('Duplicate normalized state key: ' + key)
        result[key] = v
    return result


def strict_load(model, state):
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(str(result))


def sequence_key(path):
    import re
    match = re.search(r'(set\d+)/[^/]*?(V\d+)(?:/|\.)', str(path))
    if not match:
        raise ValueError('Cannot identify sequence: ' + str(path))
    return '/'.join(match.groups())


def read_pairs(evt_list, ir_list):
    ep, ip = Path(evt_list), Path(ir_list)
    events = [x.strip() for x in ep.read_text().splitlines() if x.strip()]
    images = [x.strip() for x in ip.read_text().splitlines() if x.strip()]
    if not events or len(events) != len(images):
        raise ValueError('Unpaired/empty lists')
    pairs, seen = [], set()
    for e, i in zip(events, images):
        key = sequence_key(e)
        if key != sequence_key(i) or key in seen:
            raise ValueError('Misaligned/duplicate sequence: ' + key)
        if not Path(e).is_file() or not Path(i).is_file():
            raise FileNotFoundError((e, i))
        seen.add(key)
        with h5py.File(e, 'r') as eh, h5py.File(i, 'r') as ih:
            count = int(ih.attrs['num_imgs'])
            if count != len(ih['blur_images']):
                raise ValueError('num_imgs mismatch')
            for image in ih['blur_images'].values():
                if not all(k in image.attrs for k in ('start_idx', 'mid_idx', 'end_idx')):
                    raise ValueError('Missing read-only index cache: ' + i)
            if not all(k in ih for k in ('gt_images', 'vis_images')):
                raise ValueError('Missing reference images')
            resolution = list(map(int, eh.attrs['sensor_resolution'][:2]))
        pairs.append(dict(key=key, events=e, infrared=i, frames=count,
                          resolution=resolution, event_bytes=Path(e).stat().st_size,
                          infrared_bytes=Path(i).stat().st_size,
                          event_mtime_ns=Path(e).stat().st_mtime_ns,
                          infrared_mtime_ns=Path(i).stat().st_mtime_ns))
    return pairs


class EpochH5Dataset(Dataset):
    """Only closed metadata in parent. Epoch travels in sampler indices, not shared flags."""
    def __init__(self, args, seed, validation=False, indices=None):
        self.pairs = read_pairs(args['data_file'], args['data_file_deblur'])
        self.kwargs = copy.deepcopy(args.get('dataset_kwargs', {}))
        self.seed, self.validation = seed, validation
        skip = self.kwargs.get('skip_size', 15)
        self.samples = [(i, j) for i, p in enumerate(self.pairs)
                        for j in range(p['frames'] - skip)]
        self.population = len(self.samples)
        if indices is not None:
            chosen = [int(x) for x in Path(indices).read_text().split()]
            if len(chosen) != len(set(chosen)) or not chosen or min(chosen) < 0 or max(chosen) >= self.population:
                raise ValueError('Invalid subset indices')
            self.samples = [self.samples[i] for i in chosen]
        self._open, self._pid = {}, os.getpid()

    def __len__(self):
        return len(self.samples)

    def identity(self, epoch, index):
        sequence, frame = self.samples[index]
        key = self.pairs[sequence]['key']
        s = stable_seed(self.seed, 0 if self.validation else epoch, key, frame, 'augmentation')
        return dict(sample_id=key + ':' + str(frame), sequence=sequence,
                    frame=frame, epoch=epoch, seed=s)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_open'], state['_pid'] = {}, None
        return state

    def __getitem__(self, item):
        from data_loader.dataset import DynamicH5Dataset
        epoch, index = item
        if self._pid != os.getpid():
            if self._open:
                raise RuntimeError('Inherited HDF5 handle detected')
            self._pid = os.getpid()
        identity = self.identity(epoch, index)
        sid = identity['sequence']
        saved = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            random.seed(identity['seed'])
            np.random.seed(identity['seed'])
            torch.random.default_generator.manual_seed(identity['seed'])
            if sid not in self._open:
                p = self.pairs[sid]
                self._open[sid] = DynamicH5Dataset(p['events'], p['infrared'], **copy.deepcopy(self.kwargs))
            ds = self._open[sid]
            if ds.h5_file.mode != 'r' or ds.h5_file_deblur.mode != 'r':
                raise RuntimeError('Non-read-only HDF5')
            result = ds.__getitem__(identity['frame'], seed=identity['seed'])
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            torch.set_rng_state(saved[2])
            torch.set_num_threads(threads)
        result.update(sample_id=identity['sample_id'], augmentation_seed=identity['seed'],
                      augmentation_epoch=epoch, h5_owner_pid=os.getpid(), h5_read_only=True)
        return result

    def close(self):
        for ds in self._open.values():
            ds.h5_file.close()
            ds.h5_file_deblur.close()
        self._open = {}


class EpochBatchSampler(Sampler):
    def __init__(self, size, batch_size, seed, shuffle=True, drop_last=False):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.shuffle, self.drop_last = shuffle, drop_last
        self.configure(1, 0)

    def configure(self, epoch, next_batch):
        self.epoch, self.next_batch = epoch, next_batch
        self.order = list(range(self.size))
        if self.shuffle:
            random.Random(stable_seed(self.seed, epoch, 'order')).shuffle(self.order)
        self.total_batches = self.size // self.batch_size if self.drop_last else math.ceil(self.size / self.batch_size)
        if not 0 <= next_batch <= self.total_batches:
            raise ValueError('Invalid committed batch cursor')

    def __iter__(self):
        for b in range(self.next_batch, self.total_batches):
            ids = self.order[b * self.batch_size:(b + 1) * self.batch_size]
            yield [(self.epoch, i) for i in ids]

    def __len__(self):
        return self.total_batches - self.next_batch

    def state_dict(self):
        return dict(epoch=self.epoch, next_batch=self.next_batch, size=self.size,
                    batch_size=self.batch_size, seed=self.seed, shuffle=self.shuffle,
                    drop_last=self.drop_last, order_sha256=digest_json(self.order))


def make_loader(dataset, args, sampler):
    workers = int(args.get('num_workers', 0))
    kw = dict(batch_sampler=sampler, num_workers=workers,
              pin_memory=args.get('pin_memory', True),
              generator=torch.Generator().manual_seed(stable_seed(dataset.seed, 'loader')))
    if workers:
        kw.update(multiprocessing_context='spawn', persistent_workers=True,
                  prefetch_factor=args.get('prefetch_factor', 2))
    return DataLoader(dataset, **kw)


def shutdown_loader(loader):
    iterator = getattr(loader, '_iterator', None)
    if iterator is not None and not getattr(iterator, '_shutdown', False):
        # Stop submitting work, finish the bounded prefetched queue before joining
        # native Torch worker threads. Killing active tensor producers can abort.
        iterator._sampler_iter = iter(())
        for _ in iterator:
            pass
        iterator._shutdown_workers()
        loader._iterator = None


def source_manifest(root):
    root = Path(root)
    files = [root / x for x in ('train.py', 'train_safe.py', 'parse_config.py')]
    for folder in ('model', 'data_loader', 'utils', 'trainer', 'base', 'events_contrast_maximization'):
        files.extend((root / folder).rglob('*.py'))
    return {str(p.relative_to(root)): sha_file(p) for p in sorted(set(files)) if p.is_file()}


def initialize(model, cfg, resume=False, bounded=False):
    s = cfg['safe_training']
    init = s['initialization']
    if resume:
        return dict(kind='full_resume', original_initialization=init)
    path = Path(init['checkpoint'])
    actual_sha = sha_file(path)
    if actual_sha != init['sha256']:
        raise ValueError('Initialization checkpoint SHA mismatch')
    checkpoint = read_checkpoint(path)
    state = canonical_state(checkpoint)
    task = s['task']
    report = dict(kind=init['kind'], checkpoint=str(path), sha256=actual_sha, epoch=checkpoint.get('epoch'),
                  missing_keys=[], unexpected_keys=[])
    if task == 2:
        if init['kind'] != 'task2_from_task1':
            raise ValueError('Task2 requires only Task1 initialization')
        before = {k: state_digest(getattr(model, k).state_dict()) for k in UPSTREAM if k != 'model_evt_rec'}
        strict_load(model.model_evt_rec, state)
        after = {k: state_digest(getattr(model, k).state_dict()) for k in before}
        assert before == after
        report.update(trainable_modules_untouched=True, trainable_loaded_from_smoke=False,
                      fresh_module_hashes=after)
    else:
        if checkpoint.get('arch') not in ('Full_deblur_model', 'DataParallel'):
            raise ValueError('Task3 upstream source is not a Task2 checkpoint')
        if init['kind'] != 'task3_from_task2':
            raise ValueError('Task3 must initialize frozen upstream only')
        if init.get('screening_only', False):
            if not bounded:
                raise ValueError('Screening upstream forbidden for full training')
        else:
            provenance = json.loads(Path(init['provenance']).read_text())
            if (provenance.get('screening_only', False)
                    or provenance['selected_checkpoint_sha256'] != actual_sha
                    or provenance['completed_epochs'] < provenance['planned_epochs']
                    or provenance['planned_epochs'] != 240
                    or provenance.get('fingerprint') != checkpoint.get('fingerprint')
                    or provenance.get('split_audit_sha256') != sha_file(s['split_audit'])):
                raise ValueError('Unfinished/unverified final Task2 provenance')
        before = state_digest({k: v for k, v in model.state_dict().items() if k.split('.')[0] not in UPSTREAM})
        report['module_hashes'] = {}
        for name in UPSTREAM:
            part = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + '.')}
            if not part:
                raise ValueError('Missing upstream group: ' + name)
            strict_load(getattr(model, name), part)
            report['module_hashes'][name] = state_digest(getattr(model, name).state_dict())
        after = state_digest({k: v for k, v in model.state_dict().items() if k.split('.')[0] not in UPSTREAM})
        assert before == after
        report['fusion_random_initialization_preserved'] = True
    return report


def build_checkpoint(model, optimizer, scheduler, scaler, progress, fingerprint, parameter_names, config, sampler):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    legacy_epoch = progress['epoch'] if progress['next_batch'] else progress['completed_epochs']
    return dict(safe_schema=SCHEMA, arch=type(model).__name__, epoch=legacy_epoch,
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                rng=capture_rng(), progress=copy.deepcopy(progress), fingerprint=fingerprint,
                optimizer_parameter_names=list(parameter_names), config=config,
                sampler=sampler.state_dict(), monitor_best=progress['best'],
                module_modes={k: v.training for k, v in model.named_modules()})


def restore_checkpoint(checkpoint, model, optimizer, scheduler, scaler, fingerprint, parameter_names):
    required = {'safe_schema', 'state_dict', 'optimizer', 'scheduler', 'scaler', 'rng',
                'progress', 'fingerprint', 'optimizer_parameter_names', 'sampler', 'module_modes'}
    missing = required - set(checkpoint)
    if missing or checkpoint['safe_schema'] != SCHEMA:
        raise ValueError('Incomplete/legacy full resume: ' + str(sorted(missing)))
    if checkpoint['fingerprint'] != fingerprint:
        raise ValueError('Resume protocol/source/data fingerprint mismatch')
    if checkpoint['optimizer_parameter_names'] != list(parameter_names):
        raise ValueError('Optimizer parameter ordering mismatch')
    strict_load(model, canonical_state(checkpoint))
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    scaler.load_state_dict(checkpoint['scaler'])
    modes = dict(model.named_modules())
    if set(modes) != set(checkpoint['module_modes']):
        raise ValueError('Module-mode topology mismatch')
    for name, value in checkpoint['module_modes'].items():
        modes[name].training = value
    restore_rng(checkpoint['rng'])
    return copy.deepcopy(checkpoint['progress'])


class SafeEngine:
    def __init__(self, cfg, run_dir, resume=None, bounded=True):
        from parse_config import ConfigParser
        import model.model as architecture
        import model.loss as losses
        from trainer.trainer import Trainer
        self.cfg = copy.deepcopy(cfg)
        self.s = self.cfg['safe_training']
        self.task = int(self.s['task'])
        if self.cfg['trainer']['monitor'] != 'min val_loss':
            raise ValueError('Safe training selects only development val_loss')
        if self.task not in (2, 3):
            raise ValueError('Only Task2/3 supported')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expose exactly one CUDA GPU; no CPU/random fallback')
        if self.s['precision'] not in (['fp32', 'bf16'] if self.task == 2 else ['fp32']):
            raise ValueError('Unvalidated precision for this task')
        if self.s.get('role') == 'screening' and not bounded:
            raise ValueError('Screening config cannot start a full run')
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.cfg['trainer']['save_dir'] = str(self.run_dir)
        torch.set_num_threads(self.s.get('cpu_threads', 4))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = bool(self.s.get('cudnn_tf32', False))
        torch.backends.cuda.matmul.allow_tf32 = bool(self.s.get('matmul_tf32', False))
        seed = self.s['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.train_data = EpochH5Dataset(self.cfg['data_loader']['args'], seed,
                                         indices=self.s.get('train_indices'))
        self.valid_data = EpochH5Dataset(self.cfg['valid_data_loader']['args'], seed, True,
                                         self.s.get('validation_indices'))
        split = json.loads(Path(self.s['split_audit']).read_text())
        actual_train = sorted(p['key'] for p in self.train_data.pairs)
        actual_valid = sorted(p['key'] for p in self.valid_data.pairs)
        if actual_train != split['train_keys'] or actual_valid != split['development_keys']:
            raise ValueError('Configuration does not match audited split')
        if set(actual_train) & (set(actual_valid) | set(split['holdout_keys'])) or set(actual_valid) & set(split['holdout_keys']):
            raise ValueError('Split leakage')
        if self.task == 2 and self.s['initialization']['sha256'] != split['selected_task1_sha256']:
            raise ValueError('Task1 initialization differs from audited upstream')
        if not split['selected_task1_holdout_disjoint']:
            raise ValueError('Upstream training overlaps holdout')
        semantic = {k: copy.deepcopy(self.cfg[k]) for k in ('arch', 'optimizer', 'lr_scheduler', 'loss_ftns')}
        semantic['trainer'] = {k: self.cfg['trainer'][k] for k in ('epochs', 'val_period', 'monitor')}
        semantic['safe_training'] = {k: v for k, v in self.s.items() if k not in ('log_every', 'checkpoint_steps', 'trace_inputs')}
        semantic['data'] = {}
        for name, data in [('data_loader', self.train_data), ('valid_data_loader', self.valid_data)]:
            args = self.cfg[name]['args']
            semantic['data'][name] = dict(pairs=data.pairs, kwargs=data.kwargs, samples=data.samples,
                                         batch_size=args['batch_size'], shuffle=args.get('shuffle', False),
                                         drop_last=args.get('drop_last', False))
        semantic['split_audit_sha256'] = sha_file(self.s['split_audit'])
        semantic['sources'] = source_manifest(Path.cwd())
        semantic['environment'] = dict(torch=str(torch.__version__), numpy=np.__version__, h5py=h5py.__version__,
                                       python=sys.version.split()[0], cuda=torch.version.cuda)
        self.fingerprint = digest_json(semantic)
        (self.run_dir / 'protocol.json').write_text(json.dumps(semantic, indent=2))
        self.config = ConfigParser(copy.deepcopy(self.cfg), run_id='run')
        self.checkpoint_dir = self.config.save_dir
        self.model = getattr(architecture, self.cfg['arch']['type'])(**copy.deepcopy(self.cfg['arch']['args']))
        initialization = initialize(self.model, self.cfg, resume is not None, bounded)
        if self.task == 3:
            from utils.mi_guard import attach as guard_mi
            guard_mi(self.model)
        if self.s.get('lattice_diagnostics', False):
            from utils.lattice_diagnostics import attach
            attach(self.model)
        modules = ([getattr(self.model, k) for k in UPSTREAM if k != 'model_evt_rec']
                   if self.task == 2 else self.model.fusion_trainable_modules())
        ids = {id(p) for module in modules for p in module.parameters()}
        for p in self.model.parameters():
            p.requires_grad_(id(p) in ids)
        self.parameter_names = [k for k, p in self.model.named_parameters() if p.requires_grad]
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.model.cuda().train()
        self.optimizer = getattr(torch.optim, self.cfg['optimizer']['type'])(self.params, **self.cfg['optimizer']['args'])
        self.scheduler = getattr(torch.optim.lr_scheduler, self.cfg['lr_scheduler']['type'])(self.optimizer, **self.cfg['lr_scheduler']['args'])
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.s.get('grad_scaler', False), init_scale=1024.)
        original_forward = self.model.forward
        precision = self.s['precision']
        def forward(*args, **kwargs):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                result = original_forward(*args, **kwargs)
            if self.s.get('lattice_diagnostics', False):
                from utils.lattice_diagnostics import collect
                result = collect(self.model, result)
            return tree(result, lambda t: t.float() if t.is_floating_point() else t)
        self.model.forward = forward
        self.native = Trainer.__new__(Trainer)
        self.native.model, self.native.device = self.model, torch.device('cuda:0')
        self.native.epochs = self.cfg['trainer']['epochs']
        self.native.loss_ftns = [getattr(losses, k)(**v) for k, v in self.cfg['loss_ftns'].items()]
        self.train_sampler = EpochBatchSampler(len(self.train_data), self.cfg['data_loader']['args']['batch_size'],
                                               seed, self.cfg['data_loader']['args'].get('shuffle', True),
                                               self.cfg['data_loader']['args'].get('drop_last', False))
        self.valid_sampler = EpochBatchSampler(len(self.valid_data), 1, seed, False)
        if self.cfg['valid_data_loader']['args']['batch_size'] != 1:
            raise ValueError('Validation must use batch1')
        self.train_loader = make_loader(self.train_data, self.cfg['data_loader']['args'], self.train_sampler)
        self.valid_loader = make_loader(self.valid_data, self.cfg['valid_data_loader']['args'], self.valid_sampler)
        self.progress = dict(epoch=1, next_batch=0, global_step=0, completed_epochs=0,
                             epoch_sums={}, epoch_batches=0, best=float('inf'), not_improved=0)
        resumed_best_from = None
        if resume:
            saved = read_checkpoint(resume)
            self.progress = restore_checkpoint(saved, self.model, self.optimizer, self.scheduler,
                                                 self.scaler, self.fingerprint, self.parameter_names)
            self.train_sampler.configure(self.progress['epoch'], self.progress['next_batch'])
            if self.train_sampler.state_dict() != saved['sampler']:
                raise ValueError('Sampler cursor/order mismatch')
            # A resumed run has a new directory. Carry the previous selected
            # artifact, even when later validation never improves on it.
            if math.isfinite(self.progress['best']):
                best_path = Path(resume).parent / 'model_best.pth'
                best_state = read_checkpoint(best_path)
                if (best_state.get('fingerprint') != self.fingerprint
                        or best_state['progress']['best'] != self.progress['best']):
                    raise ValueError('Previous best checkpoint/protocol mismatch')
                atomic_save(best_state, self.checkpoint_dir / 'model_best.pth')
                resumed_best_from = str(best_path)
        report = dict(initialization=initialization, optimizer_parameter_names=self.parameter_names,
                      optimized_parameters=sum(p.numel() for p in self.params),
                      frozen_parameters=sum(p.numel() for p in self.model.parameters() if not p.requires_grad),
                      source_digest=digest_json(semantic['sources']), fingerprint=self.fingerprint,
                      resume_from=str(resume) if resume else None,
                      restored_global_step=self.progress['global_step'],
                      resumed_best_checkpoint_from=resumed_best_from,
                      formal_long_run_started=not bounded)
        (self.run_dir / 'initialization.json').write_text(json.dumps(report, indent=2))
        self.stop_requested = False
        self.writer = None
        if self.cfg['trainer'].get('tensorboard', False):
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.config.log_dir))
        # Writer/iterator setup must not perturb the restored model RNG.
        if resume:
            restore_rng(saved['rng'])

    def forward_losses(self, item, epoch, validation=False):
        if self.task == 2:
            return self.native.forward_sequence(item, all_losses=validation)
        losses, pred = self.native.forward_sequence(item, all_losses=validation, epoch=epoch)
        # Added after native loss summation: these are observations, not new penalties.
        for key, value in pred.get('lattice_terms', {}).items():
            losses['diagnostic/lattice/' + key] = value
        for key in ('reliability_ir', 'reliability_evt'):
            if key in pred:
                losses['diagnostic/' + key + '_mean'] = torch.stack([v.mean() for v in pred[key]]).mean()
        return losses

    def log(self, kind, record):
        record = dict(kind=kind, **record)
        with (self.run_dir / 'events.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        if kind != 'step' or record['global_step'] % self.s.get('log_every', 50) == 0:
            print(json.dumps(record), flush=True)

    def save(self, extra_path=None):
        self.train_sampler.configure(self.progress['epoch'], self.progress['next_batch'])
        state = build_checkpoint(self.model, self.optimizer, self.scheduler, self.scaler,
                                 self.progress, self.fingerprint, self.parameter_names,
                                 self.config, self.train_sampler)
        atomic_save(state, self.checkpoint_dir / 'latest.pth')
        if extra_path:
            atomic_save(state, self.checkpoint_dir / extra_path)
        return self.checkpoint_dir / 'latest.pth'

    def validate(self, epoch, max_batches=None):
        rng = capture_rng()
        modes = {k: v.training for k, v in self.model.named_modules()}
        sums, n = {}, 0
        self.valid_sampler.configure(0, 0)
        try:
            self.model.eval()
            with torch.no_grad():
                for item in self.valid_loader:
                    terms = self.forward_losses(item, epoch, True)
                    for k, v in terms.items():
                        value = float(v)
                        if not math.isfinite(value):
                            raise FloatingPointError('Nonfinite validation loss: ' + k)
                        sums[k] = sums.get(k, 0.) + value
                    n += 1
                    if max_batches and n >= max_batches:
                        break
            if not n:
                raise ValueError('Empty validation dataset')
            return {k: v / n for k, v in sums.items()}
        finally:
            for k, v in self.model.named_modules():
                v.training = modes[k]
            restore_rng(rng)

    def train(self, max_steps=None):
        start_step = self.progress['global_step']
        started = time.perf_counter()
        previous_handlers = {}
        def stop(*_):
            self.stop_requested = True
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, stop)
        try:
            while self.progress['epoch'] <= self.cfg['trainer']['epochs']:
                epoch = self.progress['epoch']
                self.train_sampler.configure(epoch, self.progress['next_batch'])
                identity_file = self.run_dir / ('train_epoch_%03d.json' % epoch)
                if not identity_file.exists():
                    identity_file.write_text(json.dumps(dict(sampler=self.train_sampler.state_dict(),
                        samples=[self.train_data.identity(epoch, i) for i in self.train_sampler.order]), indent=2))
                self.model.train()
                for item in self.train_loader:
                    self.optimizer.zero_grad(set_to_none=True)
                    losses = self.forward_losses(item, epoch)
                    values = {k: float(v.detach()) for k, v in losses.items()}
                    if not all(math.isfinite(v) for v in values.values()):
                        raise FloatingPointError('Nonfinite component loss; no update committed')
                    loss = losses['loss']
                    if not bool(torch.isfinite(loss).all()):
                        raise FloatingPointError('Nonfinite loss; no optimizer update committed')
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    gradients = [p.grad for p in self.params if p.grad is not None]
                    if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
                        raise FloatingPointError('Nonfinite/missing gradients; no update committed')
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.progress['global_step'] += 1
                    self.progress['next_batch'] += 1
                    self.progress['epoch_batches'] += 1
                    for k, value in values.items():
                        self.progress['epoch_sums'][k] = self.progress['epoch_sums'].get(k, 0.) + value
                    trace = dict(global_step=self.progress['global_step'], epoch=epoch,
                                 next_batch=self.progress['next_batch'], samples=item['sample_id'],
                                 augmentation_seeds=item['augmentation_seed'].tolist(),
                                 h5_owner_pids=item['h5_owner_pid'].tolist(),
                                 losses=values, lr=self.optimizer.param_groups[0]['lr'])
                    if self.s.get('trace_inputs', False):
                        trace['input_sha256'] = state_digest({k: item[k] for k in
                            ('blurry_frame', 'blurry_events', 'history_events', 'prev_history_events')})
                    self.log('step', trace)
                    if self.writer and self.progress['global_step'] % self.s.get('log_every', 50) == 0:
                        self.writer.add_scalar('train/loss', values['loss'], self.progress['global_step'])
                    if self.progress['global_step'] % self.s.get('checkpoint_steps', 200) == 0:
                        self.save()
                    if self.stop_requested or (max_steps and self.progress['global_step'] - start_step >= max_steps):
                        self.save()
                        self.log('bounded_stop', dict(global_step=self.progress['global_step'], epoch=epoch,
                                                       next_batch=self.progress['next_batch']))
                        return
                # A checkpoint at the final batch may resume here with validation pending.
                val = None
                if epoch % self.cfg['trainer']['val_period'] == 0:
                    val = self.validate(epoch)
                    if self.cfg['trainer']['monitor'] != 'min val_loss':
                        raise ValueError('Safe training selects only development val_loss')
                    improved = val['loss'] <= self.progress['best']
                    self.progress['best'] = min(val['loss'], self.progress['best'])
                    self.progress['not_improved'] = 0 if improved else self.progress['not_improved'] + 1
                else:
                    improved = False
                self.log('epoch', dict(epoch=epoch, global_step=self.progress['global_step'],
                    train={k: v / self.progress['epoch_batches'] for k, v in self.progress['epoch_sums'].items()}, validation=val))
                self.progress.update(epoch=epoch + 1, next_batch=0, completed_epochs=epoch,
                                     epoch_sums={}, epoch_batches=0)
                self.save('model_best.pth' if improved else None)
                if epoch % self.cfg['trainer']['save_period'] == 0 or epoch in self.s.get('additional_checkpoint_epochs', []):
                    self.save('checkpoint-epoch%d.pth' % epoch)
            if self.task == 2:
                best = self.checkpoint_dir / 'model_best.pth'
                if not best.is_file():
                    raise RuntimeError('Completed Task2 has no development-selected checkpoint')
                provenance = dict(selected_checkpoint=str(best), selected_checkpoint_sha256=sha_file(best),
                    completed_epochs=self.progress['completed_epochs'], planned_epochs=self.cfg['trainer']['epochs'],
                    fingerprint=self.fingerprint, split_audit_sha256=sha_file(self.s['split_audit']),
                    precision=self.s['precision'], screening_only=self.s.get('role') == 'screening')
                (self.run_dir / 'upstream_provenance.json').write_text(json.dumps(provenance, indent=2))
            self.log('completed', dict(global_step=self.progress['global_step'], completed_epochs=self.progress['completed_epochs']))
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
            elapsed = time.perf_counter() - started
            (self.run_dir / 'run_summary.json').write_text(json.dumps(dict(
                elapsed_seconds=elapsed, committed_updates_this_invocation=self.progress['global_step']-start_step,
                progress=self.progress, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                bounded=max_steps is not None), indent=2))
            self.close()

    def close(self):
        for loader in (self.train_loader, self.valid_loader):
            shutdown_loader(loader)
        self.train_data.close()
        self.valid_data.close()
        if self.writer:
            self.writer.close()
