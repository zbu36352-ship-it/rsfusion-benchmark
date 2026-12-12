import pytest
import torch
import json
from tools.export_gflops import collect
from flops_report import flop_fields, profile_flops, summary_flops


def test_profiler_matches_analytic_conv_and_matmul():
    conv = torch.nn.Conv2d(3, 4, 1, bias=False).eval()
    x = torch.ones(2, 3, 5, 5)
    a, b = torch.ones(2, 3), torch.ones(3, 4)
    with torch.inference_mode():
        measured = profile_flops(lambda: (conv(x), a @ b), batch=2)
    expected = 2 * 2 * 4 * 5 * 5 * 3 + 2 * 2 * 3 * 4
    assert measured['operator_FLOPs_partial_per_batch'] == expected
    assert measured['GFLOPs_partial_per_image'] == expected / 2 / 1e9
    assert 'PARTIAL' in measured['FLOPs_scope']


def test_fft_is_visible_as_unestimated_not_claimed_total():
    result = profile_flops(lambda: torch.fft.rfft2(torch.ones(1, 1, 8, 8)), 1)
    assert result['operator_FLOPs_partial_per_batch'] == 0
    assert any('fft' in key for key in result['operators_without_FLOPs_estimate'])


def test_old_measurement_normalizes_batch_and_preserves_unknown_fusion():
    old = {'operator_FLOPs_partial_per_batch': 6e9, 'batch': 2, 'fusion_stages': {'2': {}}}
    result = summary_flops(old)
    assert result['model_GFLOPs_partial_per_image'] == 3
    assert result['model_GFLOPs_partial_per_batch'] == 6
    assert result['fusion_GFLOPs_partial_per_image'] is None


@pytest.mark.parametrize('flops,batch', [(1, 0), (-1, 1), (float('nan'), 1)])
def test_invalid_units_are_rejected(flops, batch):
    with pytest.raises(ValueError):
        flop_fields(flops, batch)


def test_legacy_amp_count_is_not_reported_as_canonical():
    d = {'operator_FLOPs_partial_per_batch': 3e9, 'batch': 1, 'amp': True}
    assert summary_flops(d)['model_GFLOPs_partial_per_image'] is None


@pytest.mark.parametrize('matching', [True, False])
def test_export_uses_only_matching_fp32_checkpoint(tmp_path, matching):
    cfg = {'dataset': 'PIE-RGB-SAR', 'seed': 2026, 'epochs': 100, 'amp': True}
    d = {'config': cfg, 'method': 'concat', 'amp': True, 'batch': 1,
         'input_hw': [256, 256], 'precision': 'AMP', 'total_parameters': 10,
         'checkpoint_sha256': 'weights-a', 'config_sha256': 'config-a',
         'operator_FLOPs_partial_per_batch': 3e9, 'fusion_stages': {'2': {}}}
    fp32 = dict(d, amp=False, precision='FP32', operator_FLOPs_partial_per_batch=2e9,
                checkpoint_sha256='weights-a' if matching else 'weights-b')
    (tmp_path/'efficiency_amp.json').write_text(json.dumps(d))
    (tmp_path/'efficiency_fp32.json').write_text(json.dumps(fp32))
    (tmp_path/'test_metrics.json').write_text(json.dumps({'mIoU': .7, 'synthetic_only': False}))
    row = next(r for r in collect(tmp_path) if r['precision']=='AMP')
    assert row['model_GFLOPs_partial_per_image'] == (2 if matching else None)
