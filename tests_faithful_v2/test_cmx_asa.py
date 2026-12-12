"""Native-width operator equivalence, feedback timing, heads and gradients."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_faithful_v2.cmx_asa import CMXFaithful, ASAFaithful
from rsbench_m.interaction import author_classes, module_source
from rsbench_mechanism.backbone import EncoderPair, state_hash
from rsbench_mechanism.stage import asa_source


@pytest.fixture(autouse=True)
def _bounded_cpu_threads():
    old = torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def _source_ln(x, module):
    return F.layer_norm(x.permute(0, 2, 3, 1), (module.normalized_shape[0],),
                        module.weight, module.bias, 1e-6).permute(0, 3, 1, 2).contiguous()


@pytest.mark.parametrize('cls,method,index,channels', [
    (CMXFaithful, 'cmx', 2, 256), (ASAFaithful, 'asanet', 1, 128),
])
def test_native_width_interaction_forward_and_input_gradient_parity(cls, method, index, channels):
    model = cls(3, {'image_size': 64}).eval()
    if method == 'cmx':
        source = module_source('cmx')
    else:
        # Reference uses the real installed MMCV ConvModule/Dropout, rather
        # than the adapter's previously audited compatibility subset.
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.drop import build_dropout
        source = author_classes('asanet/src/layers.py', ['SFM', 'CFM', 'MLP'],
                                 {'ConvModule': ConvModule, 'build_dropout': build_dropout})
    c = model.native_widths[index]
    if method == 'cmx':
        rect = source.FeatureRectifyModule(c, reduction=1, lambda_c=.5, lambda_s=.5)
        fuse = source.FeatureFusionModule(c, reduction=1, num_heads=model.native_heads[index], norm_layer=nn.BatchNorm2d)
    else:
        rect = source.SFM(c, reduction=16); fuse = source.CFM(c, reduction=16, drop=0.)
    rect.load_state_dict(model.rectify[index].state_dict(), strict=True)
    fuse.load_state_dict(model.fuse[index].state_dict(), strict=True)
    rect.eval(); fuse.eval()
    a, b = torch.randn(2, channels, 3, 4, requires_grad=True), torch.randn(2, channels, 3, 4, requires_grad=True)
    aa, bb = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    x, y = model.project_opt[index](aa), model.project_sar[index](bb)
    if method == 'cmx':
        x, y = _source_ln(x, model.norm_opt[index]), _source_ln(y, model.norm_sar[index])
        x, y = rect(x, y)
    else:
        x, y = rect(x, y)
        x, y = _source_ln(x, model.norm_opt[index]), _source_ln(y, model.norm_sar[index])
    z = fuse(x, y)
    expected = model.feedback_opt[index](x), model.feedback_sar[index](y), z
    actual = model.interact(index, a, b)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    loss = sum(v.square().mean() for v in actual)
    reference_loss = sum(v.square().mean() for v in expected)
    gradients = torch.autograd.grad(loss, (a, b))
    reference_gradients = torch.autograd.grad(reference_loss, (aa, bb))
    for left, right in zip(gradients, reference_gradients):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    if method == 'cmx':
        assert model.fuse[2].cross.cross_attn.num_heads == 5
        assert model.fuse[2].cross.cross_attn.dim == 320


def test_cmx_native_mlp_decoder_256_interface_and_input_gradient_parity():
    model = CMXFaithful(3, {'image_size': 256}).eval()
    source = author_classes('cmx/models/decoders/MLPDecoder.py')
    reference = source.DecoderHead(in_channels=[64, 128, 320, 512], num_classes=3,
        embed_dim=512, dropout_ratio=.1, norm_layer=lambda c: nn.BatchNorm2d(c, eps=1e-3), align_corners=False).eval()
    reference.load_state_dict(model.head.state_dict(), strict=True)
    actual_inputs = [torch.randn(1, c, s, s, requires_grad=True)
                     for c, s in zip([64, 128, 320, 512], [64, 32, 16, 8])]
    reference_inputs = [x.detach().clone().requires_grad_() for x in actual_inputs]
    actual = model.head(actual_inputs); expected = reference(reference_inputs)
    assert actual.shape == (1, 3, 64, 64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ga = torch.autograd.grad(actual.square().mean(), actual_inputs)
    gb = torch.autograd.grad(expected.square().mean(), reference_inputs)
    for left, right in zip(ga, gb): torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert model.head.linear_c3.proj.in_features == 320
    assert model.head.linear_fuse[1].eps == 1e-3
    assert model.auxiliary_weights == {}


@pytest.mark.parametrize('cls', [CMXFaithful, ASAFaithful])
def test_all_host_stages_and_feedback_paths_reach_original_readout_and_gradients(cls):
    encoders = EncoderPair('resnet18', seed=2026, diagnostic=True).train()
    before = state_hash(encoders)
    model = cls(3, {'image_size': 64}).train()
    assert state_hash(encoders) == before
    called = {}; handles = []; next_inputs = {}; corrected = {}; normed = {}
    def mark(name):
        def hook(*_): called[name] = called.get(name, 0) + 1
        return hook
    for name in ('opt', 'sar'):
        for index, stage in enumerate(getattr(encoders, name).stages):
            handles.append(stage.register_forward_hook(mark(name + str(index))))
            if index > 0:
                def pre_hook(_, args, name=name, index=index): next_inputs[(name, index-1)] = args[0].detach().clone()
                handles.append(stage.register_forward_pre_hook(pre_hook))
    for index, stage in enumerate(model.rectify):
        def post(_, args, result, index=index): corrected[index] = tuple(x.detach().clone() for x in result)
        handles.append(stage.register_forward_hook(post))
        handles.append(stage.register_forward_hook(mark('rect' + str(index))))
        handles.append(model.fuse[index].register_forward_hook(mark('fuse' + str(index))))
        for name, modules in [('opt', model.norm_opt), ('sar', model.norm_sar)]:
            def norm_hook(_, args, result, name=name, index=index): normed[(name, index)] = result.detach().clone()
            handles.append(modules[index].register_forward_hook(norm_hook))
    x, y = torch.randn(2, 3, 64, 64), torch.randn(2, 1, 64, 64)
    logits = model(encoders, x, y)
    assert logits.shape == (2, 3, 64, 64)
    labels = torch.randint(0, 3, (2, 64, 64))
    loss = F.cross_entropy(logits, labels)
    if cls is ASAFaithful:
        assert model.auxiliary_weights == {'aux': .4}
        assert model.auxiliary_logits['aux'].shape == logits.shape
        loss = loss + .4 * F.cross_entropy(model.auxiliary_logits['aux'], labels)
        assert isinstance(model.head, nn.Module) and model.metadata['decoder']['channels'] == 256
    else:
        assert model.auxiliary_logits == {}
    loss.backward()
    assert torch.isfinite(loss)
    assert len(called) == 16 and all(n == 1 for n in called.values()), called
    for index in range(3):
        for name, feedback in [('opt', model.feedback_opt), ('sar', model.feedback_sar)]:
            native = corrected[index][0 if name == 'opt' else 1] if cls is CMXFaithful else normed[(name, index)]
            with torch.no_grad(): expected = feedback[index](native)
            torch.testing.assert_close(next_inputs[(name, index)], expected, rtol=0, atol=0)
    selected = [encoders.opt.stages[3][-1].conv2.weight, encoders.sar.stages[3][-1].conv2.weight]
    selected.extend(p for modules in (model.project_opt, model.project_sar, model.feedback_opt, model.feedback_sar)
                    for layer in modules for p in layer.parameters() if p.ndim > 1)
    for parameter in selected:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters())
    if cls is ASAFaithful:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.aux_head.parameters())
    for handle in handles: handle.remove()
    assert not any(type(m).__name__ == 'FPN64' for m in model.modules())
    model.eval()
    with torch.no_grad(): model(encoders.eval(), x[:1], y[:1])
    assert model.auxiliary_logits == {}


def test_asa_full_256_source_width_interface_and_shared_sfm_mapping():
    model = ASAFaithful(3, {'image_size': 256}).eval()
    encoders = EncoderPair('resnet18', diagnostic=True).eval()
    seen = []; handles = []
    for block in model.fuse:
        handles.append(block.register_forward_pre_hook(lambda _, args: seen.append(tuple(args[0].shape))))
    with torch.no_grad(): output = model(encoders, torch.randn(1, 3, 256, 256), torch.randn(1, 1, 256, 256))
    assert output.shape == (1, 3, 256, 256) and output.isfinite().all()
    assert seen == [(1, c, s, s) for c, s in zip([96, 192, 384, 768], [64, 32, 16, 8])]
    calls = []
    handle = model.rectify[0].sconv.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad(): model.rectify[0](torch.randn(2, 96, 3, 4), torch.randn(2, 96, 3, 4))
    assert len(calls) == 2
    for h in handles: h.remove()
    handle.remove()


@pytest.mark.parametrize('cls', [CMXFaithful, ASAFaithful])
def test_guards_reject_ignored_options_sampling_change_and_wrong_size_before_host(cls):
    for cfg in ({'image_size': 63}, {'image_size': 64.5}, {'image_size': True},
                {'image_size': 64, 'feedback': False}, {'heads': [1, 2, 4, 8]}):
        with pytest.raises(ValueError): cls(3, cfg)
    model = cls(3, {'image_size': 64}).eval()
    encoders = EncoderPair('resnet18', diagnostic=True).train()
    before = state_hash(encoders)
    with pytest.raises(ValueError, match='image_size'):
        model(encoders, torch.randn(2, 3, 96, 96), torch.randn(2, 1, 96, 96))
    assert state_hash(encoders) == before
    encoders.opt.stem[0].stride = (1, 1)
    with pytest.raises(ValueError, match='sampling'):
        model(encoders, torch.randn(2, 3, 64, 64), torch.randn(2, 1, 64, 64))


def test_asa_training_batch_one_fails_before_bn_statistics_mutate():
    encoders = EncoderPair('resnet18', diagnostic=True).train()
    model = ASAFaithful(3, {'image_size': 64}).train()
    before = state_hash(encoders)
    with pytest.raises(ValueError, match='batch>=2'):
        model(encoders, torch.randn(1, 3, 64, 64), torch.randn(1, 1, 64, 64))
    assert state_hash(encoders) == before
    assert model.auxiliary_logits == {}
