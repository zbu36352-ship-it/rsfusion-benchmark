from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
import yaml

from rsbench_innovation.model import build, validate_config
from rsbench_innovation.swin_host import CFFORMER_FP32, METHODS, SEEDS, WIDTHS


CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'whu_swin_t'


def load_config(method, seed=100):
    return yaml.safe_load((CONFIGS / f'{method}_seed{seed}.yaml').read_text())


def test_whu_swin_t_configs():
    for method in METHODS:
        for seed in SEEDS:
            validate_config(load_config(method, seed))
    cfg = load_config('cfformer')
    cfg.pop('cfformer_precision_policy')
    with pytest.raises(ValueError, match='FP32 FCM and FFM'):
        validate_config(cfg)


@pytest.mark.parametrize('method', ['concat', 'sagate', 'cfformer'])
def test_whu_swin_t_pyramid_and_feedback(method):
    cfg = dict(load_config(method), purpose='graph_check', backbone_checkpoint=None)
    model = build(cfg).eval()
    updated, received, pyramid = {}, {}, []

    def record_feedback(index):
        def hook(module, args, output):
            updated[index] = output[0] if method == 'sagate' else output
        return hook

    def record_input(index, branch):
        def hook(module, args):
            received[index, branch] = args[0]
        return hook

    with ExitStack() as stack:
        def register(handle):
            stack.callback(handle.remove)

        register(model.head.register_forward_pre_hook(lambda module, args: pyramid.extend(args[0])))
        if method == 'concat':
            assert [(p.in_channels, p.out_channels) for p in model.fusion.project] == [(2*c, c) for c in WIDTHS]
        else:
            blocks = model.fusion.gates if method == 'sagate' else model.fusion.correct
            for i, block in enumerate(blocks[:3]):
                register(block.register_forward_hook(record_feedback(i)))
                register(model.encoders.opt.stages[i+1].register_forward_pre_hook(record_input(i, 0)))
                register(model.encoders.sar.stages[i+1].register_forward_pre_hook(record_input(i, 1)))
        if method == 'cfformer':
            assert model.identity['adaptation']['numerical_variant'] == CFFORMER_FP32
            def assert_fp32(module, args, output):
                assert not torch.is_autocast_enabled('cpu')
                outputs = output if isinstance(output, tuple) else (output,)
                assert all(t.dtype == torch.float32 for t in (*args, *outputs))
            for block in (*model.fusion.correct, *model.fusion.fuse):
                register(block.register_forward_hook(assert_fp32))
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=method == 'cfformer'):
            logits = model(torch.randn(1, 3, 256, 256), torch.randn(1, 1, 256, 256))

    assert logits.shape == (1, 7, 256, 256)
    assert torch.isfinite(logits).all()
    assert [tuple(x.shape) for x in pyramid] == [(1, c, 64 >> i, 64 >> i) for i, c in enumerate(WIDTHS)]
    if method != 'concat':
        for i in range(3):
            for branch, tensor in enumerate(updated[i]):
                assert received[i, branch] is tensor
