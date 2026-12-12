"""Source equivalence and complete CMF adapted graph participation."""
import copy

import pytest
import torch

from rsbench_faithful.cmf import CMFFaithful
from rsbench_m.pyramid import cmf_source
from rsbench_mechanism.backbone import EncoderPair, state_hash


def test_cmf_author_attention_forward_and_input_gradients():
    torch.set_num_threads(2)
    model = CMFFaithful(3, {'image_size': 64}).eval()
    native = cmf_source()
    config = native.config.get_CTranS_config()
    reference = native.ChannelTransformer_cross(config, False, 32, [64, 128, 256, 512], [8, 4, 2, 1]).eval()
    reference.load_state_dict(model.cross.state_dict(), strict=True)
    widths = [64, 128, 256, 512] * 2
    sizes = [32, 16, 8, 4] * 2
    left = [torch.randn(1, c, s, s, requires_grad=True) for c, s in zip(widths, sizes)]
    right = [x.detach().clone().requires_grad_() for x in left]
    out = model.cross(*left)[:8]
    expected = reference(*right)[:8]
    for a, b in zip(out, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    sum(v.square().mean() for v in out[:4]).backward()
    sum(v.square().mean() for v in expected[:4]).backward()
    for a, b in zip(left, right):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_cmf_complete_graph_uses_cse_native_decoder_and_all_host_stages():
    torch.set_num_threads(2)
    encoders = EncoderPair('resnet18', diagnostic=True).eval()
    initial = state_hash(encoders)
    model = CMFFaithful(3, {'image_size': 64}).eval()
    assert state_hash(encoders) == initial
    names = ['cross', 'self_attention', 'cse_opt', 'cse_sar', 'top_pool', 'top_unpool']
    called = {name: 0 for name in names}
    handles = []
    def record(name):
        def hook(*_): called[name] += 1
        return hook
    for name in names:
        handles.append(getattr(model, name).register_forward_hook(record(name)))
    for stream in ('opt', 'sar'):
        for i, stage in enumerate(getattr(encoders, stream).stages):
            name = stream + str(i); called[name] = 0
            handles.append(stage.register_forward_hook(record(name)))
    x = torch.randn(1, 3, 64, 64)
    y = torch.randn(1, 1, 64, 64)
    logits = model(encoders, x, y)
    assert logits.shape == (1, 3, 64, 64)
    torch.nn.functional.cross_entropy(logits, torch.randint(0, 3, (1, 64, 64))).backward()
    assert all(value == 1 for value in called.values()), called
    for p in [model.cse_opt[1].weight, model.cse_sar[1].weight,
              model.decoder.conv5_3_D.weight, model.decoder.conv1_1_D.weight,
              encoders.opt.stages[3][-1].conv2.weight, encoders.sar.stages[3][-1].conv2.weight]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    for handle in handles: handle.remove()
    assert not any(type(m).__name__ == 'FPN64' for m in model.modules())
    assert len(model.cross.encoder.layer) == 4
    assert len(model.self_attention.encoder.layer) == 4


def test_cmf_rejects_unregistered_size_and_options():
    with pytest.raises(ValueError): CMFFaithful(3, {'image_size': 63})
    with pytest.raises(ValueError): CMFFaithful(3, {'heads': 8})
    model = CMFFaithful(3, {'image_size': 64})
    with pytest.raises(ValueError, match='registered'):
        model(None, torch.randn(1, 3, 96, 96), torch.randn(1, 1, 96, 96))
