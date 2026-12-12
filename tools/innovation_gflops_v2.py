"""Count fusion and full-model inference work for the 31 innovation methods."""
import argparse
from collections import Counter as Calls
from contextlib import ExitStack, contextmanager
import csv
import gc
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.overrides import TorchFunctionMode
import yaml

from rsbench_innovation import model as models, runtime
from rsbench_innovation.flops import external_rules, module_scopes
from rsbench_innovation.flops_ops import Counter, spec, tensors

PROTOCOL = 'UNIFIED_INFERENCE_FMA2_V2_20261029'
FORMULA = 'INNOVATION_FULLMODEL_FORMULA_APPENDIX_V2_20261029'
DATASETS = {'whu': 7, 'potsdam': 6, 'potsdam_rgb_nir': 6}
METHODS = (
    'concat', 'add', 'mean', 'esanet_se', 'sagate', 'ddhrnet', 'asanet',
    'dcifnet', 'asd', 'taffn', 'cmx', 'cmfnet', 'ftransunet', 'mcanet',
    'cfformer', 'miefnet', 'mrfs', 'whfnet', 'pad', 'fdmfnet', 'msffnet',
    'affnet', 'mobanet', 'multisenseseg', 'mfnet', 'm2dino', 'mambadiffusion',
    'refnet', 'sigma', 'fmtunet', 'mcfmamba',
)
LATEST = {
    'dcifnet': 'PAPER_PAIM_SIGMOID_CHANNEL_SPLIT_V1',
    'taffn': 'PAPER_TRIPLET32_SAR_SPATIAL_OPTICAL_V2',
    'fdmfnet': 'HARD_RECT_FFT_STE_BOUNDARY_MI_V2',
    'affnet': 'FDF_SDA_LEARNED_VIS_HAAR_L1_V2',
}
FFT = {getattr(torch.fft, name): name for name in ('fft2', 'ifft2', 'rfft2', 'irfft2')}
SCAN_COUNTS = {
    'refnet': ('external::selective_scan_cuda_core.fwd', 16),
    'mambadiffusion': ('external::selective_scan_cuda_core.fwd', 72),
    'sigma': ('external::sigma.selective_scan', 24),
    'fmtunet': ('external::mamba2.selective_scan', 16),
    'mcfmamba': ('external::mamba2.selective_scan', 10),
}
WAVE_COUNTS = {
    'external::pywt.dwt2': 2, 'external::pywt.idwt2': 4,
    'external::numpy.channel_normalize': 4, 'external::numpy.SAR_abs_eps_log1p': 1,
}


class V2Counter(Counter):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op = func._schema.name.split('::')[-1]
        if self.suppressed:
            return func(*args, **kwargs)
        if op == 'upsample_linear1d':
            x = args[0]
            y = func(*args, **kwargs)
            schema = func._schema.arguments
            values = {arg.name: kwargs.get(arg.name, arg.default_value) for arg in schema}
            values.update((arg.name, value) for arg, value in zip(schema, args))
            if values['align_corners'] or values.get('output_size') is None:
                self.record(str(func), [spec(x)], [spec(y)], 0,
                            'V2 linear interpolation requires explicit size and align_corners=False', 'UNSUPPORTED')
            else:
                length = y.shape[-1]
                work = 3*y.numel() + y.shape[0]*length + 4*length + 1
                self.record(str(func), [spec(x)], [spec(y)], work, 'V2 linear1d:3E+BL+4L+1')
            return y
        if op == 'reciprocal' and args[0].is_complex():
            y = func(*args, **kwargs)
            self.record(str(func), [spec(args[0])], [spec(y)], 6*y.numel(), 'V2 complex reciprocal:6E')
            return y
        if op.startswith('_fft_') or op.startswith('fft_') and op not in self.ZERO:
            y = func(*args, **kwargs)
            self.record(str(func), [spec(x) for x in tensors(args)],
                        [spec(x) for x in tensors(y)], 0, 'logical FFT boundary not observed', 'UNSUPPORTED')
            return y
        return super().__torch_dispatch__(func, types, args, kwargs)


class LogicalFFT(TorchFunctionMode):
    """Count a public 2D FFT once and suppress its dispatched implementation."""
    def __init__(self, counter):
        self.counter = counter

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = FFT.get(func)
        if name is None or self.counter.suppressed:
            return func(*args, **kwargs)
        x = args[0] if args else kwargs['input']
        shape = args[1] if len(args)>1 else kwargs.get('s')
        dims = args[2] if len(args)>2 else kwargs.get('dim', (-2, -1))
        norm = args[3] if len(args)>3 else kwargs.get('norm')
        self.counter.suppressed += 1
        try:
            y = func(*args, **kwargs)
        finally:
            self.counter.suppressed -= 1
        dims = tuple(d % x.ndim for d in dims)
        inverse = name.startswith('i')
        real = 'rfft' in name
        full = y if name == 'irfft2' else x
        lengths = [full.shape[d] for d in dims]
        if shape is not None:
            lengths = [actual if requested == -1 else requested
                       for actual, requested in zip(lengths, shape)]
        area = math.prod(lengths)
        planes = math.prod(n for d,n in enumerate(x.shape) if d not in dims)
        work = (2.5 if real else 5) * planes * area * math.log2(area)
        if norm == 'ortho' or (norm == 'forward' and not inverse) or (norm in (None, 'backward') and inverse):
            work += y.numel() * (2 if y.is_complex() else 1)
        self.counter.record('logical::'+name, [spec(x)], [spec(y)], work,
                            'V2 logical FFT with output normalization', 'THEORETICAL_ESTIMATE')
        return y


@contextmanager
def inference_scopes(model, counter, calls):
    original = model.fusion.forward_features

    def fusion_forward(*args, **kwargs):
        counter.stack.append(('fusion', 'fusion.forward_features'))
        try:
            return original(*args, **kwargs)
        finally:
            counter.stack.pop()

    def watch(name):
        def hook(module, inputs, output):
            calls[name] += 1
        return hook

    with ExitStack() as stack:
        # Root operations are other. Nested encoder/head hooks override fusion.
        stack.enter_context(module_scopes(model, counter))
        stack.enter_context(patch.object(model.fusion, 'forward_features', fusion_forward))
        for name, stream in model.encoders.named_children():
            for index, layer in enumerate(stream.stem):
                stack.callback(layer.register_forward_hook(watch(f'{name}.stem.{index}')).remove)
            for stage, blocks in enumerate(stream.stages):
                for block, layer in enumerate(blocks):
                    stack.callback(layer.register_forward_hook(watch(f'{name}.{stage}.{block}')).remove)
        stack.callback(model.head.register_forward_hook(watch('head')).remove)
        counter.stack.append(('other', 'model.forward'))
        yield


def count_forward(model, method, classes, inputs):
    counter = V2Counter(exclude_auxiliary_mse=method == 'pad')
    calls = Calls()
    model.eval()
    with torch.inference_mode(), torch.autocast(inputs[0].device.type, enabled=False), \
            torch.backends.cudnn.flags(enabled=False), torch.backends.mkldnn.flags(enabled=False):
        reference = model(*inputs)
        with inference_scopes(model, counter, calls), external_rules(model, counter) as audits, \
                LogicalFFT(counter), counter:
            output = model(*inputs)
    torch.testing.assert_close(output, reference, atol=1e-6, rtol=1e-5)
    if tuple(output.shape) != (1,classes,256,256) or not torch.isfinite(output).all().item():
        raise ValueError(f'Invalid logits {tuple(output.shape)}')
    report = counter.result(batch=1)
    ledger = report['operator_ledger']
    counts = Calls()
    for row in ledger:
        if row['operator'].startswith(('external::', 'logical::')):
            counts[row['operator']] += row['calls']
    expected = dict([SCAN_COUNTS[method]]) if method in SCAN_COUNTS else {}
    if method == 'whfnet':
        expected.update(WAVE_COUNTS)
    if method == 'pad':
        expected.update({'logical::rfft2':4, 'logical::irfft2':4})
    if method == 'fdmfnet':
        expected.update({'logical::fft2':8, 'logical::ifft2':16})
    for operator, count in expected.items():
        if counts[operator] != count:
            raise ValueError(f'{operator}: expected {count} calls, observed {counts[operator]}')
    if len(calls) != 25 or set(calls.values()) != {1}:
        raise ValueError(f'Unexpected public encoder/head calls: {calls}')
    groups = report['classified_partial_FLOPs']
    if not math.isclose(sum(groups.values()), sum(row['FLOPs'] for row in ledger), rel_tol=1e-12, abs_tol=1e-5):
        raise ValueError('Operation ledger does not reconcile')
    # The root auxiliary loss bookkeeping is outside the prediction.
    # Positive root arithmetic must be audited before it can enter the totals.
    if groups['other']:
        report.update(status='INCOMPLETE_ROOT_ARITHMETIC', GFLOPs_model=None, GFLOPs_fusion=None,
                      GFLOPs_by_group=None)
    if method in ('add', 'mean') and groups['fusion'] != 491520*(1 if method == 'add' else 2):
        raise ValueError('Pure elementwise baseline formula mismatch')
    report.update(protocol=PROTOCOL, formula_revision=FORMULA, measurement_scope='full_model',
                  output_shape=list(output.shape), operator_calls=dict(counts), external_audits=audits,
                  prediction_matches_reference=True, execution_invariants=dict(calls),
                  fft_accounting_boundary='logical_transform', excluded_auxiliary_mse=method=='pad')
    return report


def baseline_entries():
    from work import potsdam_rgb_nir_adapter, run_add_mean_serial
    original = models.validate_config
    run_add_mean_serial.install()
    models.validate_config = original
    sys.modules['rsbench_innovation.rgb_nir_baselines'] = potsdam_rgb_nir_adapter
    return {
        'standard': {key: models.BASELINES[key] for key in ('add_r18_fpn64', 'mean_r18_fpn64')},
        'nir': {'add_r18_fpn64': ('rgb_nir_baselines','AddInnovationBaseline'),
                'mean_r18_fpn64': ('rgb_nir_baselines','MeanInnovationBaseline')},
    }


def build_model(dataset, method, entries):
    method_id = method+'_r18_fpn64'
    folder = ROOT/'configs/innovation/resnet18'/dataset/'full'
    path = folder/f'{method_id}_seed100.yaml'
    if not path.is_file() and method in ('add', 'mean') and dataset != 'potsdam_rgb_nir':
        # The official serial driver derives these parameter-free baselines from Concat.
        path = folder/'concat_r18_fpn64_seed100.yaml'
    cfg = yaml.safe_load(path.read_text())
    if cfg['classes'] != DATASETS[dataset] or cfg['mechanism']['image_size'] != 256:
        raise ValueError('Standard class/size configuration mismatch')
    cfg = dict(cfg, method=method_id, purpose='graph_check', backbone_checkpoint=None)
    with patch.dict(models.BASELINES, entries['nir' if dataset=='potsdam_rgb_nir' else 'standard']):
        model = models.build(cfg)
    variant = model.fusion.metadata.get('fusion_variant')
    if method in LATEST and variant != LATEST[method]:
        raise ValueError(f'{method}: expected {LATEST[method]}, got {variant}')
    return model, path, cfg, variant


def write_summary(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        fields = ('dataset','method','classes','variant','status','GFLOPs_fusion','GFLOPs_model','detail')
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dataset', choices=DATASETS, nargs='+', default=list(DATASETS))
    parser.add_argument('--method', choices=METHODS, nargs='+', default=list(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    source = runtime.source_lock()['sha256']
    entry_sources = {str(path.relative_to(ROOT)): runtime.file_sha(path) for path in (
        Path(__file__).resolve(), ROOT/'work/run_add_mean_serial.py', ROOT/'work/potsdam_rgb_nir_adapter.py')}
    entries = baseline_entries()
    generator = torch.Generator().manual_seed(100)
    cpu_inputs = tuple(torch.randn(1, channels, 256, 256, generator=generator) for channels in (3,1))
    import hashlib
    hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in cpu_inputs]
    inputs = tuple(x.to(device) for x in cpu_inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in dict.fromkeys(args.dataset):
        for method in dict.fromkeys(args.method):
            path = args.output/dataset/(method+'.json')
            report = dict(dataset=dataset, method=method, classes=DATASETS[dataset],
                          protocol=PROTOCOL, formula_revision=FORMULA, measurement_scope='full_model',
                          source_sha256=source, entry_source_sha256=entry_sources, device=str(device),
                          torch=str(torch.__version__), cuda=torch.version.cuda, FP32=True, AMP=False, TF32=False,
                          input_shapes=[list(x.shape) for x in inputs], input_sha256=hashes,
                          input_description='fixed CPU generator seed 100, standard normal, post-normalization boundary',
                          weights='architecture_initialized', checkpoint_sha256=None)
            net = None
            try:
                net, cfg_path, cfg, variant = build_model(dataset, method, entries)
                report.update(variant=variant, config_path=str(cfg_path.relative_to(ROOT)),
                              config_file_sha256=runtime.file_sha(cfg_path), config_sha256=runtime.digest(cfg))
                report.update(count_forward(net.to(device), method, DATASETS[dataset], inputs))
            except Exception as exc:
                report.update(status='FAILED', GFLOPs_fusion=None, GFLOPs_model=None,
                              error=f'{type(exc).__name__}: {exc}')
            runtime.write_json(path, report)
            rows.append(dict(report, detail=path.relative_to(args.output).as_posix()))
            write_summary(args.output/'summary.csv', rows)
            print(dataset,method,report['status'],report.get('GFLOPs_fusion'),report.get('GFLOPs_model'),
                  report.get('error',''),flush=True)
            del net
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    return int(any(row['GFLOPs_model'] is None for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
