"""Independent training/measurement driver; never edits the locked feature track."""
import copy
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rsbench.data import PairedDataset, SyntheticDataset, audit_splits, verify_fingerprints
from rsbench.metrics import SegmentationMetrics
from run import atomic_checkpoint, worker_seed
from .model import DecisionBenchmarkModel, METHODS
from .calibration import estimate_prior
from .provenance import ROOT, source_lock, verify_sources, file_sha


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(dataset, cfg, device, train=False):
    workers = cfg.get('workers', 2)
    extra = dict(persistent_workers=False, prefetch_factor=cfg.get('prefetch_factor', 2)) if workers else {}
    return DataLoader(dataset, batch_size=cfg['batch_size'] if train else 1,
                      shuffle=train, drop_last=train, num_workers=workers,
                      pin_memory=device.type == 'cuda', worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(cfg['seed']), **extra)


def _capture_rng(loaders, device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                loaders={key: value.generator.get_state() for key, value in loaders.items()})


def _restore_rng(state, loaders, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda'])
    for key, value in loaders.items():
        value.generator.set_state(state['loaders'][key])


def validate_cfg(cfg):
    if cfg.get('method') not in METHODS or cfg.get('backbone', 'resnet18') != 'resnet18':
        raise ValueError('Expected efn/df_fcn with resnet18')
    if cfg.get('feedback', False) or cfg.get('fusion_stages', []):
        raise ValueError('Pure decision track has no selected feature stages or feedback')
    if cfg.get('persistent_workers', False):
        raise ValueError('Epoch resume requires persistent_workers=false')
    if cfg.get('classes', 0) < 2 or cfg.get('epochs', 0) <= 0 or cfg.get('batch_size', 0) < 1:
        raise ValueError('Invalid class count, epochs or batch size')


@torch.inference_mode()
def evaluate(model, loader, device, amp=False):
    model.eval()
    metrics = SegmentationMetrics(model.cfg['classes'], device)
    for opt, sar, label, _ in loader:
        opt, sar, label = (value.to(device, non_blocking=True) for value in (opt, sar, label))
        with torch.autocast(device_type=device.type, enabled=amp):
            output = model(opt, sar)
        metrics.update(output, label)
    return metrics.compute()


def train(cfg, output, *, device='cpu', synthetic=False, validation_only=False,
          resume=None, stop_after_epoch=None, stop_request=None):
    cfg = copy.deepcopy(cfg)
    validate_cfg(cfg)
    output, device = Path(output), torch.device(device)
    if cfg.get('dataset') == 'SYNTHETIC_ONLY' and not synthetic:
        raise ValueError('Synthetic config cannot produce real-data results')
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested training device is unavailable')
    lock = source_lock()
    identity = (dict(status='SYNTHETIC_ONLY') if synthetic else
                audit_splits(cfg['manifests'], cfg.get('strict_scene', True)))
    if not synthetic:
        if not cfg.get('data_fingerprint_manifest'):
            raise ValueError('Real decision runs require audited data fingerprints')
        identity['raw_file_sha256'] = verify_fingerprints(cfg)
    state = None
    if resume:
        resume = Path(resume).resolve()
        if resume.parent != output.resolve() or resume.name != 'last.pt':
            raise ValueError('Resume last.pt in the same output directory')
        if (output / 'run_summary.json').exists() or (output / 'test_metrics.json').exists():
            raise ValueError('Run completed/evaluated; do not repeat test evaluation')
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if state.get('resume_version') != 'decision-v1':
            raise ValueError('Not a decision-track resume checkpoint')
        if state['config'] != cfg or state['synthetic'] != synthetic or state['validation_only'] != validation_only:
            raise ValueError('Resume config/mode must match exactly, including total epochs')
        if state['source_lock'] != lock or state['data_identity'] != identity:
            raise ValueError('Training source or data changed since checkpoint')
        if state['device_type'] != device.type or state['torch_version'] != torch.__version__:
            raise ValueError('Resume requires the same Torch/device type')
        if state['best_checkpoint_sha256'] and file_sha(output / 'best.pt') != state['best_checkpoint_sha256']:
            raise ValueError('Best checkpoint is missing or changed')
    else:
        output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    _seed(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    datasets = {key: (SyntheticDataset(cfg, n=cfg.get('synthetic_samples', 4)) if synthetic
                      else PairedDataset(path, cfg, train=key == 'train'))
                for key, path in cfg['manifests'].items() if not (validation_only and key == 'test')}
    required = {'train', 'val'} if validation_only else {'train', 'val', 'test'}
    if not required.issubset(datasets):
        raise ValueError('Separate train/val/test manifests required')
    loaders = {key: _loader(data, cfg, device, key == 'train') for key, data in datasets.items()}
    if not len(loaders['train']):
        raise ValueError('Train split smaller than batch size')
    model = DecisionBenchmarkModel(cfg).to(device)
    calibration = dict(status='NOT_REQUIRED_EFN')
    if state:
        model.load_state_dict(state['model'])
        calibration = state['calibration']
    elif cfg['method'] == 'df_fcn':
        options = cfg.get('decision', {})
        if synthetic:
            calibration = dict(status='SYNTHETIC_ONLY_UNIFORM', prior=[1 / cfg['classes']] * cfg['classes'])
        elif options.get('prior') is not None:
            if options.get('prior_mode') != 'explicit_ablation':
                raise ValueError('Manual prior must be labeled explicit_ablation')
            calibration = dict(status='EXPLICIT_PRIOR_ABLATION', prior=options['prior'])
        else:
            calibration = estimate_prior(cfg, options.get('prior_smoothing', 1.0))
        model.fusion.set_prior(calibration['prior'])
    amp = device.type == 'cuda' and cfg.get('amp', True)
    environment = dict(python=platform.python_version(), torch=torch.__version__, device=str(device),
                       cuda_runtime=torch.version.cuda if device.type == 'cuda' else None,
                       source_lock=lock, upstream=verify_sources(), specification=model.specification(),
                       deterministic_warn_only=True, TF32=False)
    if state is None:
        write_json(output / 'config.json', cfg)
        write_json(output / 'split_audit.json', identity)
        write_json(output / 'environment.json', environment)
        write_json(output / 'calibration.json', calibration)
        write_json(output / 'model_spec.json', dict(model.specification(), model_repr=str(model),
                    total_parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    _seed(cfg['seed'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    total_steps = cfg['epochs'] * len(loaders['train'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (1 - min(step / total_steps, 1)) ** .9)
    scaler = torch.amp.GradScaler('cuda', enabled=amp, init_scale=cfg.get('amp_init_scale', 1024.))
    history, first_epoch, global_step, best, best_epoch, skipped = [], 0, 0, -1., None, 0
    if state:
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        history, first_epoch, global_step = state['history'], state['epoch'], state['global_step']
        best, best_epoch, skipped = state['best_val_mIoU'], state['best_epoch'], state['skipped_updates']
        _restore_rng(state['rng'], loaders, device)
        del state
    for epoch in range(first_epoch, cfg['epochs']):
        model.train()
        if cfg.get('freeze_encoder_bn', False):
            for name, layer in model.named_modules():
                if 'encoder' in name and isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
        if device.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started, sums, count, epoch_skips = time.perf_counter(), {}, 0, 0
        for opt, sar, target, _ in loaders['train']:
            opt, sar, target = (value.to(device, non_blocking=True) for value in (opt, sar, target))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                model(opt, sar)
                loss, parts = model.training_loss(target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite decision loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.), error_if_nonfinite=not amp)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not amp or scaler.get_scale() >= old_scale:
                global_step += 1
                scheduler.step()
            else:
                epoch_skips += 1
                skipped += 1
                if scaler.get_scale() < 1:
                    raise RuntimeError('Persistent AMP nonfinite gradients')
            for key, value in dict(loss=loss, **parts).items():
                sums[key] = sums.get(key, 0) + value.detach()
            count += 1
            model._training_state = None
        if device.type == 'cuda':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None
        val = evaluate(model, loaders['val'], device, amp)
        history.append(dict(epoch=epoch + 1, **{key: float(value / count) for key, value in sums.items()},
                            train_seconds=seconds, train_peak_allocated_MiB=peak, val=val,
                            lr=scheduler.get_last_lr()[0], amp_skipped_updates=epoch_skips,
                            amp_loss_scale=scaler.get_scale()))
        if val['mIoU'] is not None and val['mIoU'] > best:
            best, best_epoch = val['mIoU'], epoch + 1
            atomic_checkpoint(dict(model=model.state_dict(), config=cfg, epoch=best_epoch,
                                   best_val_mIoU=best, source_lock=lock, calibration=calibration,
                                   synthetic=synthetic, specification=model.specification()), output / 'best.pt')
        write_json(output / 'history.json', history)
        atomic_checkpoint(dict(resume_version='decision-v1', config=cfg, model=model.state_dict(),
                               synthetic=synthetic, validation_only=validation_only, device_type=device.type,
                               torch_version=torch.__version__, source_lock=lock, data_identity=identity,
                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                               history=history, epoch=epoch + 1, global_step=global_step, best_val_mIoU=best,
                               best_epoch=best_epoch, skipped_updates=skipped, calibration=calibration,
                               best_checkpoint_sha256=file_sha(output / 'best.pt') if best_epoch else None,
                               rng=_capture_rng(loaders, device)), output / 'last.pt')
        print(json.dumps(dict(epoch=epoch + 1, loss=history[-1]['loss'], val_mIoU=val['mIoU'], synthetic=synthetic)), flush=True)
        stopping = (stop_after_epoch is not None and epoch + 1 >= stop_after_epoch) or (stop_request or {}).get('stop')
        if stopping and epoch + 1 < cfg['epochs']:
            write_json(output / 'paused.json', dict(completed_epochs=epoch + 1, test_model_evaluation_performed=False))
            return
    if best_epoch is None:
        raise RuntimeError('No valid checkpoint selected by validation')
    best_state = torch.load(output / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_state['model'])
    if not validation_only:
        result = evaluate(model, loaders['test'], device, amp)
        result.update(best_epoch=best_epoch, synthetic_only=synthetic, track=model.specification()['track'])
        write_json(output / 'test_metrics.json', result)
    elif synthetic:
        write_json(output / 'validation_only.json', dict(synthetic_only=True, test_model_evaluation_performed=False))
    write_json(output / 'run_summary.json', dict(completed_epochs=len(history), best_epoch=best_epoch,
                best_val_mIoU=best, optimizer_steps=global_step, amp_skipped_updates=skipped,
                total_train_seconds=sum(row['train_seconds'] for row in history), device=str(device),
                test_model_evaluation_performed=not validation_only, synthetic_only=synthetic,
                checkpoint_sha256=file_sha(output / 'best.pt'), efficiency_requires_separate_measurement=True,
                ranking_eligible=not synthetic and not validation_only and cfg['epochs'] == 100))
    if (output / 'paused.json').exists():
        (output / 'paused.json').unlink()


def measure(cfg, checkpoint, output, *, device='cpu', size=256, batch=1, warmup=20, repeats=100, amp=False):
    from measure_efficiency import benchmark
    from flops_report import profile_flops
    output, checkpoint, device = Path(output), Path(checkpoint), torch.device(device)
    if output.exists():
        raise FileExistsError('Preserve existing measurement: ' + str(output))
    if size < 32 or size % 32 or min(batch, repeats) < 1 or warmup < 0:
        raise ValueError('size must be a positive multiple of 32; batch/repeats positive')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved['config'] != cfg or saved['source_lock'] != source_lock():
        raise ValueError('Measurement config/source must match the trained checkpoint')
    build = dict(cfg, pretrained=False)
    model = DecisionBenchmarkModel(build).to(device).eval()
    model.load_state_dict(saved['model'])
    opt = torch.randn(batch, cfg['opt_channels'], size, size, device=device)
    sar = torch.randn(batch, cfg['sar_channels'], size, size, device=device)
    amp = amp and device.type == 'cuda'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
        result = benchmark(lambda: model(opt, sar), device, warmup, repeats)
        logits = model.branch_logits(opt, sar)
        core = benchmark(lambda: model.fuse_logits(*logits)[0], device, warmup, repeats)
        with torch.autocast(device_type=device.type, enabled=False):
            flops = profile_flops(lambda: model(opt.float(), sar.float()), batch)
    write_json(output, dict(method=cfg['method'], config=cfg, trained_checkpoint=str(checkpoint),
               checkpoint_sha256=file_sha(checkpoint), source_lock=source_lock(), synthetic_only=saved['synthetic'],
               precision='AMP_WITH_FP32_DECISION' if amp else 'FP32', device=str(device), batch=batch, input_hw=[size, size],
               timing_scope='resident tensors, two complete encoders + two FPNs + decision rule; excludes loader/H2D',
               total_parameters=sum(p.numel() for p in model.parameters()), model=result,
               images_per_second=batch * 1000 / result['mean_ms'], decision_only=core,
               decision_only_scope='cached branch logits; never substitute for end-to-end FPS',
               **flops))
