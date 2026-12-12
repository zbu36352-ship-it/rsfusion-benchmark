import argparse
import json
import statistics
import time
import hashlib
import copy
from pathlib import Path

import torch
import yaml
from flops_report import profile_flops
from rsbench.data import write_json
from rsbench.model import BenchmarkModel, WIDTHS
from run import environment, seed_all


def benchmark(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    values = []
    for _ in range(repeats):
        if device.type == 'cuda':
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end))
        else:
            start = time.perf_counter()
            fn()
            values.append((time.perf_counter() - start) * 1000)
    ordered = sorted(values)
    return {'mean_ms': statistics.mean(values), 'median_ms': statistics.median(values),
            'std_ms': statistics.pstdev(values), 'warmup':warmup,'repeats':repeats,
            'p95_ms': ordered[min(len(ordered) - 1, int(.95 * len(ordered)))],
            'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None,
            'incremental_peak_MiB': (torch.cuda.max_memory_allocated() - baseline) / 2**20 if device.type == 'cuda' else None,
            'peak_reserved_MiB': torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None,
            'samples_ms': values}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--method')
    p.add_argument('--checkpoint')
    p.add_argument('--output', required=True)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--amp', action='store_true')
    args = p.parse_args()
    if Path(args.output).exists(): p.error('Output exists; choose a new filename to preserve measurements')
    if args.size % 32 or min(args.size, args.batch, args.repeats) <= 0 or args.warmup < 0:
        p.error('size must be positive multiple of 32; batch/repeats positive')
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        cfg = checkpoint['config']
    elif args.method:
        cfg['method'] = args.method
    build_cfg = copy.deepcopy(cfg)
    build_cfg['pretrained'] = False
    seed_all(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = BenchmarkModel(build_cfg).to(device).eval()
    if args.checkpoint:
        model.load_state_dict(checkpoint['model'])
    opt = torch.randn(args.batch, cfg['opt_channels'], args.size, args.size, device=device)
    sar = torch.randn(args.batch, cfg['sar_channels'], args.size, args.size, device=device)
    amp = device.type == 'cuda' and args.amp
    result = {'method': cfg['method'], 'config': cfg, 'batch': args.batch, 'input_hw': [args.size, args.size],
              'amp': amp, 'timing_scope': 'resident tensors; excludes data loader/H2D; eager mode',
              'trained_checkpoint': args.checkpoint, 'environment': environment(),
              'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() if args.checkpoint else None,
              'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
              'precision': 'AMP_FP16_WITH_FP32_ISLANDS' if amp else 'FP32',
              'warmup':args.warmup,'repeats':args.repeats,
              'total_parameters': sum(p.numel() for p in model.parameters()),
              'fusion_specifications': {k:m.specification() for k,m in getattr(model,'fusions',{}).items()},
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
        result['model'] = benchmark(lambda: model(opt, sar), device, args.warmup, args.repeats)
        result['model']['images_per_second'] = args.batch * 1000 / result['model']['mean_ms']
        result['fusion_stages'] = {}
        if hasattr(model, 'fusions'):
            # Capture actual encoder outputs. Artificial FP32 features under AMP
            # gave a different module boundary dtype from end-to-end inference.
            inputs = {}
            hooks = [fusion.register_forward_pre_hook(lambda module, values, key=key: inputs.update({key:tuple(v.detach().clone() for v in values)}))
                     for key,fusion in model.fusions.items()]
            model(opt,sar)
            for hook in hooks: hook.remove()
            for key, fusion in model.fusions.items():
                a,b = inputs[key]
                info = benchmark(lambda: fusion(a, b), device, args.warmup, args.repeats)
                unused=sum(p.numel() for n,p in fusion.named_parameters() if '.global_att2.' in n)
                info.update(parameters=sum(p.numel() for p in fusion.parameters()),
                            author_registered_unused_parameters=unused,feature_shape=list(a.shape), feature_dtype=str(a.dtype),
                            timing_scope='full wrapped fusion; includes rectification/token conversion/PAD penalty; excludes encoder and decoder',
                            memory_scope='incremental peak above resident full model and captured features; total peak is not isolated module memory',
                            input_source='actual encoder boundary tensors from end-to-end forward')
                # Count a canonical FP32 forward independent of timing precision.
                with torch.autocast(device_type=device.type, enabled=False):
                    info.update(profile_flops(lambda: fusion(a.float(), b.float()), args.batch))
                info['FLOPs_precision'] = 'FP32_REFERENCE'
                result['fusion_stages'][key] = info
        with torch.autocast(device_type=device.type, enabled=False):
            result.update(profile_flops(lambda: model(opt.float(), sar.float()), args.batch))
        result['FLOPs_precision'] = 'FP32_REFERENCE'
        result['FLOPs_warning'] = result['FLOPs_scope']
        result['FLOPs_reporting_code_sha256'] = hashlib.sha256(Path(__file__).with_name('flops_report.py').read_bytes()).hexdigest()
    write_json(args.output, result)
    print(json.dumps({k: result[k] for k in ('method', 'total_parameters', 'GFLOPs_partial_per_image', 'FLOPs_scope', 'model')}, indent=2))


if __name__ == '__main__':
    main()
