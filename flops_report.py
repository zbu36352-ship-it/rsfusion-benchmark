"""Auditable units for PyTorch profiler's partial forward-operation estimate."""
import math

FLOPS_SCOPE = 'PARTIAL: torch.profiler supported operators; not total model FLOPs'
FLOPS_CONVENTION = '1 multiply-add = 2 FLOPs for counted conv/matmul; 1 GFLOP = 1e9 FLOPs'


def flop_fields(flops, batch):
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        raise ValueError('batch must be a positive integer')
    if isinstance(flops, bool) or not isinstance(flops, (int, float)) or not math.isfinite(flops) or flops < 0:
        raise ValueError('FLOPs must be finite and nonnegative')
    return {
        'operator_FLOPs_partial_per_batch': flops,
        'GFLOPs_partial_per_batch': flops / 1e9,
        'GFLOPs_partial_per_image': flops / batch / 1e9,
        'FLOPs_scope': FLOPS_SCOPE,
        'FLOPs_convention': FLOPS_CONVENTION,
    }


def profile_flops(fn, batch):
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
        fn()
    events = prof.key_averages()
    counted = {e.key: e.flops for e in events if e.flops and e.flops > 0}
    result = flop_fields(sum(counted.values()), batch)
    result['counted_operator_FLOPs_per_batch'] = counted
    # Zero-estimate entries can be wrappers, memory ops or real arithmetic.
    # Their presence is NOT an estimate of the amount of missing arithmetic.
    result['operators_without_FLOPs_estimate'] = sorted(e.key for e in events if e.key.startswith('aten::') and not e.flops)
    result['unestimated_operator_note'] = 'Includes wrappers/memory ops and uncounted arithmetic; no coverage percentage inferred. FFT/scan/normalization/softmax/interpolation may be omitted.'
    return result


def summary_flops(efficiency):
    fields = flop_fields(efficiency['operator_FLOPs_partial_per_batch'], efficiency['batch'])
    legacy_amp = efficiency.get('amp', False) and efficiency.get('FLOPs_precision') != 'FP32_REFERENCE'
    stages = efficiency.get('fusion_stages', {})
    # Old measurements have no per-stage FLOPs. Preserve unknown instead of zero.
    fusion = (sum(s['GFLOPs_partial_per_image'] for s in stages.values())
              if all('GFLOPs_partial_per_image' in s for s in stages.values()) else None)
    return {
        'model_GFLOPs_partial_per_image': None if legacy_amp else fields['GFLOPs_partial_per_image'],
        'model_GFLOPs_partial_per_batch': None if legacy_amp else fields['GFLOPs_partial_per_batch'],
        'fusion_GFLOPs_partial_per_image': None if legacy_amp else fusion,
        'FLOPs_precision': 'UNAVAILABLE_LEGACY_AMP' if legacy_amp else 'FP32_REFERENCE',
        'FLOPs_scope': fields['FLOPs_scope'],
        'FLOPs_convention': fields['FLOPs_convention'],
    }
