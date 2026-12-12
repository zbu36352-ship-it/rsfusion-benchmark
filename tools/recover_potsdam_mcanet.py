"""Isolated Potsdam MCAM precision recovery and serial continuation.

Original checkpoints and completed methods are never overwritten. Only the
MCAM attention arithmetic uses FP32; the rest retains the saved AMP recipe.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import torch
import yaml
from rsbench_innovation import runtime as rt
from rsbench_innovation.model import build
from rsbench_innovation.extended import ChunkedMCAM
import mcanet_fp32_recovery as precision
from run_potsdam_seed100_serial import make_plan

DEFAULT = ROOT / 'runs/potsdam_seed100_group2_full100_no_pilot_20261030_224752_91295'
METHOD = 'mcanet_r18_fpn64'


def load_original(parent):
    old = parent / 'full' / METHOD
    cfg = yaml.safe_load((parent / 'configs' / f'{METHOD}_seed100.yaml').read_text())
    assert cfg['dataset'] == 'POTSDAM_AAMANTE_RGB_NDSM' and cfg['method'] == METHOD
    assert cfg['amp'] is True and rt._prepare_training(cfg, False, True) == 100
    locks = json.loads((old / 'locks.json').read_text())
    assert locks['source'] == rt.canonical(rt.source_lock()), 'Original source changed'
    assert locks['config_sha256'] == rt.digest(cfg), 'Original config changed'
    state = torch.load(old / 'last.pt', map_location='cpu', weights_only=False)
    best = torch.load(old / 'best.pt', map_location='cpu', weights_only=False)
    assert state['locks'] == best['locks'] == locks
    assert len(state['history']) == state['epoch_completed'] + 1
    assert state['device'] == 'cuda'
    precision.check_finite(state['model'], 'model')
    precision.check_finite(state['optimizer'], 'optimizer')
    precision.check_finite(best['model'], 'best_model')
    return old, cfg, locks, state, best


def enable_patch():
    precision.enable_patch()
    original = rt.source_lock
    def source_lock():
        source = original()
        source['potsdam_recovery_driver_sha256'] = rt.file_sha(Path(__file__))
        source['sha256'] = rt.digest({k: v for k, v in source.items() if k != 'sha256'})
        return source
    rt.source_lock = source_lock


class DiagnosticLocated(Exception):
    pass


def diagnose(parent, dest):
    old, cfg, locks, state, best = load_original(parent)
    rt.seed_all(cfg['seed'])
    model = build(cfg).cuda()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    total = 100 * len(rt.make_loader(cfg, 'train', 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (1-min(step,total)/total)**cfg.get('poly_power', .9))
    scaler = torch.amp.GradScaler('cuda', init_scale=cfg['amp_init_scale'])
    rt.load_checkpoint(old/'last.pt', model, optimizer, scheduler, scaler, locks, torch.device('cuda'))
    original = ChunkedMCAM.attend
    record = {'checkpoint': str(old/'last.pt'), 'epoch': state['epoch_completed']+2,
              'checkpoint_tensors_finite': True, 'scope': 'DIAGNOSTIC_NO_CHECKPOINT_WRITES'}
    def attend(qs, qo, ks, ko, vs, vo):
        for name, q, k in [('sar', qs, ks), ('rgb', qo, ko)]:
            score = q @ k
            if not torch.isfinite(score).all():
                with torch.autocast('cuda', enabled=False):
                    fp = q.float() @ k.float()
                record.update(location='MCAM_QK', modality=name, dtype=str(score.dtype),
                              fp32_finite=bool(torch.isfinite(fp).all()), fp32_max_abs=float(fp.detach().abs().max()))
                rt.write_json(dest/'diagnosis.json', record)
                raise DiagnosticLocated(json.dumps(record))
        result = original(qs, qo, ks, ko, vs, vo)
        if not torch.isfinite(result).all():
            fp = precision.fp32_attend(qs, qo, ks, ko, vs, vo)
            record.update(location='MCAM_VALUE_PRODUCT', fp32_finite=bool(torch.isfinite(fp).all()))
            rt.write_json(dest/'diagnosis.json', record)
            raise DiagnosticLocated(json.dumps(record))
        return result
    ChunkedMCAM.attend = staticmethod(attend)
    try:
        rt.train_epoch(cfg, model, rt.make_loader(cfg, 'train', state['epoch_completed']+1), optimizer, scheduler, scaler)
    except DiagnosticLocated as exc:
        print(exc, flush=True)
        return
    raise RuntimeError('Failure not reproduced; no repair prepared')


def prepare(parent, dest):
    if (dest/'recovery.json').exists():
        raise ValueError('Recovery already prepared; use verify or continue')
    old, cfg, locks, state, best = load_original(parent)
    diagnostic = json.loads((dest/'diagnosis.json').read_text())
    assert diagnostic['fp32_finite'], 'FP32 did not resolve diagnosed nonfinite attention'
    enable_patch()
    new_locks = copy.deepcopy(locks)
    new_locks['source'] = rt.canonical(rt.source_lock())
    full = dest/'full'
    full.mkdir(parents=True, exist_ok=False)
    provenance = {'policy': precision.POLICY, 'original_run': str(old),
                  'original_checkpoint_sha256': rt.file_sha(old/'last.pt'),
                  'original_best_sha256': rt.file_sha(old/'best.pt'), 'original_locks': locks,
                  'original_epochs_completed': state['epoch_completed']+1,
                  'precision_change_starts_at_epoch': state['epoch_completed']+2,
                  'status': 'MIXED_PRECISION_HISTORY_EXPLICIT_NUMERICAL_RECOVERY',
                  'preserved': 'config, model, optimizer, scheduler, scaler, RNG, history and best validation checkpoint',
                  'note': 'Earlier epochs use original FP16 MCAM attention; resumed epochs use FP32 MCAM attention. Report this numerical exception.'}
    rt.write_json(dest/'recovery.json', provenance)
    (dest/'locked_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    rt.write_json(full/'config.json', cfg)
    rt.write_json(full/'locks.json', new_locks)
    state['locks'] = new_locks
    best['locks'] = new_locks
    torch.save(state, full/'last.pt')
    torch.save(best, full/'best.pt')
    rt.write_json(full/'history.json', state['history'])
    print('Prepared; next epoch', state['epoch_completed']+2, flush=True)


class VerifiedBoundary(BaseException):
    pass


def train_recovery(dest, stop_after=None):
    enable_patch()
    cfg = yaml.safe_load((dest/'locked_config.yaml').read_text())
    provenance = json.loads((dest/'recovery.json').read_text())
    assert provenance['policy'] == precision.POLICY
    write = rt.write_json
    def write_json(path, value):
        if Path(path).name == 'receipt.json':
            value = copy.deepcopy(value)
            value['numerical_recovery'] = provenance
        write(path, value)
    rt.write_json = write_json
    if stop_after is not None:
        state = torch.load(dest/'full/last.pt', map_location='cpu', weights_only=False)
        allowed = stop_after-state['epoch_completed']-1
        assert allowed > 0, 'Verification epoch already completed'
        original = rt.train_epoch
        calls = 0
        def train_epoch(*args, **kwargs):
            nonlocal calls
            if calls >= allowed:
                raise VerifiedBoundary()
            calls += 1
            return original(*args, **kwargs)
        rt.train_epoch = train_epoch
    try:
        rt.train(cfg, torch.device('cuda'), dest/'full', resume=dest/'full/last.pt', skip_pilot=True)
    except VerifiedBoundary:
        rt.write_json(dest/'verification.json', {'status':'PASS', 'epoch_completed':stop_after,
                      'test_consulted':False, 'checkpoint_saved':True, 'policy':precision.POLICY})
        print('Verified and checkpoint saved through epoch', stop_after, flush=True)


def continue_group(parent, dest):
    # Keep the precision patch in a child process; later methods retain base code.
    def invoke(args, log):
        with log.open('a') as stream:
            process = subprocess.Popen([sys.executable]+args, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end='', flush=True)
                stream.write(line); stream.flush()
            if process.wait():
                raise RuntimeError('Stopped; see '+str(log))
    receipt = dest/'full/receipt.json'
    if not receipt.exists():
        invoke([str(Path(__file__)), 'run', '--original-root', str(parent), '--dest', str(dest)], dest/'continuation.log')
    result = json.loads(receipt.read_text())
    assert result['status'] == 'COMPLETED' and result['epochs_completed'] == 100
    if not (dest/'efficiency_amp256.json').exists():
        invoke([str(Path(__file__)), 'profile', '--original-root', str(parent), '--dest', str(dest)], dest/'profile.log')
    completed = [{'method':METHOD, 'receipt':str(receipt), 'efficiency':str(dest/'efficiency_amp256.json')}]
    cli = str(ROOT/'tools/innovation_benchmark.py')
    for item in make_plan(2):
        method = item['method']
        if method not in ['whfnet_r18_fpn64', 'mambadiffusion_r18_fpn64']:
            continue
        cfg_path = parent/'configs'/f'{method}_seed100.yaml'
        if not cfg_path.exists():
            cfg_path.write_text(yaml.safe_dump(item['config'], sort_keys=False))
        assert yaml.safe_load(cfg_path.read_text()) == item['config']
        full = parent/'full'/method
        receipt_path = full/'receipt.json'
        if not receipt_path.exists():
            args = [cli,'--train','--skip-pilot','--device','cuda','--config',str(cfg_path),'--run-dir',str(full)]
            if full.exists():
                assert (full/'last.pt').exists(), 'Incomplete run without epoch checkpoint'
                args += ['--resume',str(full/'last.pt')]
            invoke(args, parent/'logs'/f'{method}_train.log')
        r = json.loads(receipt_path.read_text())
        assert r['status'] == 'COMPLETED' and r['epochs_completed'] == 100
        output = parent/'efficiency'/f'{method}_amp256.json'
        if not output.exists():
            invoke([cli,'--profile','--device','cuda','--config',str(cfg_path),'--checkpoint',str(full/'best.pt'),
                    '--receipt',str(receipt_path),'--size','256','--output',str(output)], parent/'logs'/f'{method}_profile.log')
        completed.append({'method':method, 'receipt':str(receipt_path), 'efficiency':str(output)})
    original = json.loads((parent/'progress.json').read_text())
    rt.write_json(dest/'group2_completion.json', {'status':'COMPLETED', 'previously_completed':original['completed'],
                                               'continued':completed})
    print('Group 2 completed. Recovery summary:', dest/'group2_completion.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['diagnose','prepare','verify','run','profile','continue'])
    parser.add_argument('--original-root', type=Path, default=DEFAULT)
    parser.add_argument('--dest', type=Path)
    args = parser.parse_args()
    parent = args.original_root.resolve()
    dest = (args.dest or parent/'mcanet_fp32_recovery_v1').resolve()
    torch.set_num_threads(2)
    os.environ.setdefault('OMP_NUM_THREADS','2')
    os.environ.setdefault('MKL_NUM_THREADS','2')
    os.environ['PYTHONUNBUFFERED'] = '1'
    if args.action == 'run':
        train_recovery(dest); return  # Child inherits the parent's serial lock.
    if args.action == 'profile':
        enable_patch()
        cfg = yaml.safe_load((dest/'locked_config.yaml').read_text())
        result = rt.profile(cfg, torch.device('cuda'), dest/'full/best.pt', dest/'full/receipt.json', 256)
        result['numerical_recovery'] = json.loads((dest/'recovery.json').read_text())
        rt.write_json(dest/'efficiency_amp256.json', result); return
    with (ROOT/'runs/.potsdam_seed100_serial.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == 'diagnose': diagnose(parent, dest)
        elif args.action == 'prepare': prepare(parent, dest)
        elif args.action == 'verify':
            provenance = json.loads((dest/'recovery.json').read_text())
            train_recovery(dest, provenance['original_epochs_completed']+1)
        elif args.action == 'continue': continue_group(parent, dest)


if __name__ == '__main__':
    main()
