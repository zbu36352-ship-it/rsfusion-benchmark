import argparse
import copy
import hashlib
import json
import os
import platform
import random
import time
import subprocess
import sys
import signal
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader

from rsbench.data import PairedDataset, SyntheticDataset, audit_splits, write_json, verify_fingerprints
from rsbench.metrics import SegmentationMetrics
from rsbench.model import BenchmarkModel


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_seed(_):
    # The parent finishes the current epoch on Ctrl+C; workers must not exit.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def environment():
    try:
        gpu_state = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,temperature.gpu,power.draw,clocks.current.sm', '--format=csv'], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        gpu_state = 'UNAVAILABLE'
    return {'python': platform.python_version(), 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'command': sys.argv, 'gpu_state_at_capture': gpu_state,
            'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
            'gpu_capability': torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
            'platform': platform.platform(), 'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted([*Path('rsbench').glob('*.py'), *Path('tools').glob('*.py'), Path('run.py'), Path('measure_efficiency.py')])},
            'reproducibility': {'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                                'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
                                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                                'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32},
            'upstream': json.loads(Path('third_party/source_manifest.json').read_text()) if Path('third_party/source_manifest.json').exists() else None}


def evaluate(model, loader, device, amp):
    model.eval()
    metrics = SegmentationMetrics(model.cfg['classes'], device)
    with torch.inference_mode():
        for opt, sar, label, _ in loader:
            opt, sar, label = (x.to(device, non_blocking=True) for x in (opt, sar, label))
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(opt, sar)
            metrics.update(logits, label)
    return metrics.compute()


def make_loader(dataset, cfg, train=False):
    workers=cfg.get('workers',2)
    options={'persistent_workers':cfg.get('persistent_workers',False),
             'prefetch_factor':cfg.get('prefetch_factor',2)} if workers>0 else {}
    return DataLoader(dataset, batch_size=cfg['batch_size'] if train else 1,
                      shuffle=train, drop_last=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(cfg['seed']),**options)


def atomic_checkpoint(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state(loaders):
    return {'python':random.getstate(), 'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loaders':{k:v.generator.get_state() for k,v in loaders.items()}}


def restore_rng(state, loaders):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda'])
    for k,v in loaders.items(): v.generator.set_state(state['loaders'][k])


def train(cfg, output, synthetic=False, validation_only=False, resume=None, stop_after_epoch=None, stop_request=None):
    if cfg.get('resumable') and cfg.get('workers',2)>0 and cfg.get('persistent_workers',False):
        raise ValueError('Resumable training requires persistent_workers=false to reproduce epoch-boundary worker RNG')
    saved = None
    if resume is not None:
        resume = Path(resume).resolve()
        if (output/'run_summary.json').exists():
            raise ValueError('Run already completed; resume would repeat final test evaluation')
        if resume.parent != output.resolve():
            raise ValueError('--resume must be last.pt in the same --output directory')
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        if saved.get('resume_version') != 1 or not saved.get('resumable'):
            raise ValueError('Checkpoint lacks resumable state; old best.pt is not a continuation checkpoint')
        if saved['config'] != cfg or saved['synthetic'] != synthetic or saved['validation_only'] != validation_only:
            raise ValueError('Resume config/mode must match exactly, including total epochs; do not extend a 50-epoch schedule')
        original_env = json.loads((output/'environment.json').read_text())
        current_env = environment()
        keys = [k for k in original_env['source_sha256'] if k=='run.py' or k.startswith('rsbench/')]
        if any(original_env['source_sha256'][k]!=current_env['source_sha256'].get(k) for k in keys) or original_env['upstream']!=current_env['upstream']:
            raise ValueError('Training source/upstream changed since checkpoint; resume refused')
        if any(original_env[k]!=current_env[k] for k in ['torch','cuda_runtime','device']):
            raise ValueError('Resume requires the same Torch/CUDA/device environment')
    else:
        output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    audit = {'status': 'SYNTHETIC_ONLY'} if synthetic else audit_splits(cfg['manifests'], cfg.get('strict_scene', True))
    if not synthetic and cfg.get('data_fingerprint_manifest'):
        audit['all_raw_file_sha256']=verify_fingerprints(cfg)
    if saved is not None:
        if audit != json.loads((output/'split_audit.json').read_text()):
            raise ValueError('Data/split audit differs from the original run')
        resumes_path=output/'resume_events.json'
        resumes=json.loads(resumes_path.read_text()) if resumes_path.exists() else []
        resumes.append({'checkpoint':str(resume),'completed_epoch':saved['epoch'],'environment':environment()})
        write_json(resumes_path,resumes)
    else:
        write_json(output / 'split_audit.json', audit)
        write_json(output / 'config.json', cfg)
        write_json(output / 'environment.json', environment())
    datasets = {s: SyntheticDataset(cfg) if synthetic else PairedDataset(p, cfg, train=(s == 'train')) for s, p in cfg['manifests'].items() if not(validation_only and s=='test')}
    if not ({'train','val'} if validation_only else {'train', 'val', 'test'}).issubset(datasets):
        raise ValueError('Separate train, val and test manifests required; test is not a model-selection set')
    loaders = {s: make_loader(d, cfg, s == 'train') for s, d in datasets.items()}
    if len(loaders['train']) == 0:
        raise ValueError('Training split smaller than batch_size')
    model = BenchmarkModel(cfg).to(device)
    # Fusion constructors consume different amounts of RNG. Reset data RNG so
    # workers=0 also receives the same augmentation stream across methods.
    seed_all(cfg['seed'])
    write_json(output / 'model_spec.json', {
        'model_repr': str(model), 'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_registered_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'fusion_parameters': {k: sum(p.numel() for p in m.parameters()) for k,m in getattr(model,'fusions',{}).items()},
        'fusion_specifications': {k:m.specification() for k,m in getattr(model,'fusions',{}).items()},
        'author_registered_unused_parameter_names': [n for n,_ in model.named_parameters() if '.global_att2.' in n],
        'optimizer': 'AdamW', 'optimizer_defaults': dict(lr=cfg['lr'],weight_decay=cfg['weight_decay'],betas=[.9,.999],eps=1e-8),
        'scheduler': 'LambdaLR polynomial exponent=0.9 per optimizer step', 'training_loss': 'mean CE(ignore=255) + sum(weighted module auxiliary losses)',
        'augmentation': 'paired native crop + independent p=0.5 horizontal/vertical flips',
        'drop_last': True, 'data_counts': {s:len(d) for s,d in datasets.items()},
        'steps_per_epoch': len(loaders['train']), 'validation_batch_size': 1,
        'pretrained_weights': 'torchvision ResNet18 IMAGENET1K_V1' if cfg.get('pretrained') else None,
        'track': 'strategy_baseline' if cfg['method'] in {'rgb','sar','early_concat','late_logits'} else 'interactive_features' if cfg.get('feedback') else 'terminal_features'})
    (output / 'requirements.freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and cfg['amp'],init_scale=cfg.get('amp_init_scale',65536.0))
    amp = device.type == 'cuda' and cfg['amp']
    total_steps = cfg['epochs'] * len(loaders['train'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (1 - min(step / total_steps, 1)) ** .9)
    best, global_step, skipped_updates = -1., 0, 0
    log = []
    first_epoch=0
    best_snapshot=None
    if saved is not None:
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        best=saved['best_val_mIoU']; global_step=saved['global_step']; skipped_updates=saved['skipped_updates']
        first_epoch=saved['epoch']; log=saved['history']; best_snapshot=saved['best_checkpoint']
        atomic_checkpoint(best_snapshot,output/'best.pt')
        write_json(output/'history.json',log)
        restore_rng(saved['rng'],loaders)
    for epoch in range(first_epoch,cfg['epochs']):
        model.train()
        if cfg.get('freeze_encoder_bn', False):
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.BatchNorm2d) and 'encoder' in name:
                    module.eval()
        if device.type == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        losses, ce_losses, aux_losses = [], [], []
        epoch_skips=0
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for opt, sar, label, _ in loaders['train']:
            any_valid=bool((label!=255).any())
            opt, sar, label = (x.to(device, non_blocking=True) for x in (opt, sar, label))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(opt, sar)
                # Mean cross entropy is NaN for entirely ignored samples.
                ce = F.cross_entropy(logits, label, ignore_index=255) if any_valid else logits.sum() * 0
                loss = ce + model.aux_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {global_step}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # unscale_ has already recorded AMP overflow. Let GradScaler skip
            # that optimizer update and lower the scale rather than crashing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.), error_if_nonfinite=not amp)
            old_scale=scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updated=not amp or scaler.get_scale()>=old_scale
            if updated:
                scheduler.step();global_step+=1
            else:
                epoch_skips+=1;skipped_updates+=1
                if scaler.get_scale()<1:
                    raise RuntimeError('Persistent AMP nonfinite gradients at loss scale <1; inspect the method/data')
            # Summarize scalars once per epoch, avoiding three extra GPU/CPU
            # synchronizations on every optimization step.
            losses.append(loss.detach())
            ce_losses.append(ce.detach())
            aux_losses.append(model.aux_loss.detach())
        train_peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        val_start=time.perf_counter()
        val = evaluate(model, loaders['val'], device, amp)
        if device.type=='cuda': torch.cuda.synchronize()
        validation_seconds=time.perf_counter()-val_start
        log.append({'epoch': epoch + 1, 'loss': torch.stack(losses).double().mean().item(), 'ce_loss':torch.stack(ce_losses).double().mean().item(),
                    'aux_loss':torch.stack(aux_losses).double().mean().item(), 'train_seconds': train_seconds,
                    'validation_seconds':validation_seconds,
                    'amp_skipped_updates':epoch_skips,'amp_loss_scale':scaler.get_scale(),
                    'train_images_per_second_including_loader_H2D': len(loaders['train'])*cfg['batch_size']/train_seconds,
                    'train_peak_allocated_MiB': train_peak, 'lr': scheduler.get_last_lr()[0], 'val': val})
        write_json(output / 'history.json', log)
        print(json.dumps({'epoch': epoch + 1, 'loss': log[-1]['loss'], 'val_mIoU': val['mIoU']}), flush=True)
        if val['mIoU'] is not None and val['mIoU'] > best:
            best = val['mIoU']
            atomic_checkpoint({'model': model.state_dict(), 'config': cfg, 'best_val_mIoU': best, 'epoch': epoch + 1,
                        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict()}, output / 'best.pt')
            best_snapshot=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
        if cfg.get('resumable'):
            atomic_checkpoint({'resume_version':1,'resumable':True,'model':model.state_dict(),
                'config':cfg,'synthetic':synthetic,'validation_only':validation_only,
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'epoch':epoch+1,'best_val_mIoU':best,'best_checkpoint':best_snapshot,
                'global_step':global_step,'skipped_updates':skipped_updates,'history':log,
                'rng':rng_state(loaders)},output/'last.pt')
        stopping=(stop_request is not None and stop_request.get('stop')) or (stop_after_epoch is not None and epoch+1>=stop_after_epoch)
        if stopping and epoch+1<cfg['epochs']:
            write_json(output/'paused.json',{'completed_epochs':epoch+1,'resume_checkpoint':'last.pt','test_model_evaluation_performed':False})
            print(f'Paused after epoch {epoch+1}; resume from {output / "last.pt"}',flush=True)
            return
    if (output/'paused.json').exists(): (output/'paused.json').unlink()
    if not (output / 'best.pt').exists():
        raise RuntimeError('No valid validation pixels; no checkpoint selected')
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    if validation_only:
        write_json(output/'validation_only.json',{'best_val_mIoU':best,'best_epoch':checkpoint['epoch'],
                                                'test_model_evaluation_performed':False,'synthetic_only':synthetic})
    else:
        result = evaluate(model, loaders['test'], device, amp)
        result.update(best_epoch=checkpoint['epoch'], synthetic_only=synthetic)
        write_json(output / 'test_metrics.json', result)
    write_json(output / 'run_summary.json', {'total_train_seconds':sum(x['train_seconds'] for x in log),
        'completed_epochs':len(log),'optimizer_steps':global_step,'best_epoch':checkpoint['epoch'],
        'amp_skipped_updates':skipped_updates,
        'test_model_evaluation_performed':not validation_only,
        'checkpoint_sha256':hashlib.sha256((output/'best.pt').read_bytes()).hexdigest(),
        'synthetic_only':synthetic,'efficiency_requires_separate_measurement':True})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--method')
    p.add_argument('--seed', type=int)
    p.add_argument('--output', required=True)
    p.add_argument('--synthetic', action='store_true', help='Pipeline test only; never paper results')
    p.add_argument('--validation-only',action='store_true',help='Hyperparameter pilot; do not run model inference on the test split')
    p.add_argument('--resume',help='Resume an epoch-boundary last.pt with the unchanged total training schedule')
    p.add_argument('--stop-after-epoch',type=int,help='Pause after this completed epoch without changing the planned total budget')
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if cfg.get('dataset') == 'SYNTHETIC_ONLY' and not args.synthetic:
        p.error('Synthetic configuration requires --synthetic; it is not a real-data experiment')
    if args.method:
        cfg['method'] = args.method
    if args.seed is not None:
        cfg['seed'] = args.seed
        cfg['init_seed'] = args.seed
    if (args.resume or args.stop_after_epoch) and not cfg.get('resumable'):
        p.error('Set resumable: true in the config for pause/resume')
    stop_request={'stop':False}
    def request_stop(signum,frame):
        if cfg.get('resumable'):
            stop_request['stop']=True
            print('Stop requested: finishing current epoch and validation, then atomically saving last.pt. Please wait.',flush=True)
        else:
            raise KeyboardInterrupt
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    train(cfg, Path(args.output), args.synthetic, args.validation_only,args.resume,args.stop_after_epoch,stop_request)


if __name__ == '__main__':
    main()
