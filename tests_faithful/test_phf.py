import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_faithful.phf import PHFFaithful
from rsbench_mechanism.backbone import EncoderPair, state_hash
from rsbench_m.pyramid import phf_source, _module, _source


torch.set_num_threads(2)


def _numerical_and_gradient_parity(actual, reference, shapes):
    reference.load_state_dict(actual.state_dict(), strict=True)
    actual.eval(); reference.eval()
    xs = [torch.randn(shape, requires_grad=True) for shape in shapes]
    ys = [x.detach().clone().requires_grad_() for x in xs]
    a, b = actual(*xs), reference(*ys)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.square().mean().backward(); b.square().mean().backward()
    for x, y in zip(xs, ys):
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
        assert torch.isfinite(x.grad).all()
    for (name, p), (other, q) in zip(actual.named_parameters(), reference.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


def test_phf_author_amf_and_gru_output_input_and_parameter_gradient_parity():
    model = PHFFaithful(6, {'image_size': 64})
    author = phf_source()
    _numerical_and_gradient_parity(model.amf[1], author.NormInteraction(128),
                                  [(2, 128, 8, 8), (2, 128, 8, 8)])
    _numerical_and_gradient_parity(model.gru[0], author.convGRU(512, 256, 256),
                                  [(2, 512, 4, 4), (2, 256, 4, 4)])
    _numerical_and_gradient_parity(model.se_opt[0], author.SEBlock(64, 4), [(2, 64, 8, 8)])


def test_phf_se_feedback_all_stages_and_only_finest_head_with_both_stream_gradients():
    encoders = EncoderPair('resnet18', diagnostic=True).eval()
    initial = state_hash(encoders)
    model = PHFFaithful(6, {'image_size': 64}).eval()
    assert state_hash(encoders) == initial
    trace, handles = {}, []
    def output(name):
        def save(module, args, value): trace[name] = value
        return save
    def incoming(name):
        def save(module, args): trace[name] = args[0]
        return save
    for stream in ('opt', 'sar'):
        for i in range(4):
            handles.append(getattr(model, 'se_'+stream)[i].register_forward_hook(output(f'{stream}_se{i}')))
            handles.append(getattr(encoders, stream).stages[i].register_forward_pre_hook(incoming(f'{stream}_stage{i}')))
    for i, layer in enumerate(model.amf):
        handles.append(layer.register_forward_hook(output(f'amf{i}')))
    for i, layer in enumerate(model.gru):
        handles.append(layer.register_forward_hook(output(f'gru{i}')))
    handles.append(model.classifier.register_forward_pre_hook(incoming('head_input')))
    opt = torch.randn(2, 3, 64, 64, requires_grad=True)
    sar = torch.randn(2, 1, 64, 64, requires_grad=True)
    logits = model(encoders, opt, sar)
    assert logits.shape == (2, 6, 64, 64)
    for stream in ('opt', 'sar'):
        for i in range(3):
            assert trace[f'{stream}_stage{i+1}'] is trace[f'{stream}_se{i}']
    assert [trace[f'amf{i}'].shape[1:] for i in range(4)] == [
        (64,16,16), (128,8,8), (256,4,4), (512,2,2)]
    assert trace['head_input'] is trace['gru2']
    assert isinstance(model.top[1], nn.InstanceNorm2d)
    assert not any('fpn' in name.lower() for name, _ in model.named_modules())
    target = torch.randint(6, (2,64,64))
    F.cross_entropy(logits,target).backward()
    for value in (opt, sar):
        assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum()>0
    for blocks in (model.se_opt, model.se_sar, model.amf, model.gru):
        for block in blocks:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
    for stream in ('opt','sar'):
        for stage in getattr(encoders,stream).stages:
            assert stage[-1].conv2.weight.grad is not None
    for handle in handles: handle.remove()
    assert state_hash(encoders) == initial  # eval traversal/initialization must not mutate host state


def test_phf_locked_variance_and_gate_equation_are_not_silently_replaced():
    fn = _module('phf_function', _source('phfnet', 'models/module/function.py'))
    x = torch.tensor([[[[1., 2.], [4., 8.]]]])
    mean, std = fn.calc_mean_std(x)
    torch.testing.assert_close(std.flatten(), (x.flatten().var(correction=1)+1e-5).sqrt().reshape(1))
    assert not torch.isclose(std.flatten(), (x.flatten().var(correction=0)+1e-5).sqrt()).all()
    cell = PHFFaithful(6, {'image_size':64}).gru[-1]
    coarse, fine = torch.randn(2,128,8,8), torch.randn(2,64,8,8)
    gate = torch.sigmoid(cell.conv_x_r(coarse)+cell.conv_h_r(fine))
    candidate = cell.conv(coarse)+cell.conv_u(fine)
    expected = gate*fine.tanh()+(1-gate)*candidate.tanh()
    torch.testing.assert_close(cell(coarse,fine), expected, rtol=0,atol=0)


def test_phf_fail_closed_on_degenerate_or_unregistered_input_contract():
    with pytest.raises(ValueError, match='spatial statistics'):
        PHFFaithful(6, {'image_size':32})
    model = PHFFaithful(6, {'image_size':64}).eval()
    encoders=EncoderPair('resnet18', diagnostic=True).eval()
    with pytest.raises(ValueError, match='configured square'):
        model(encoders, torch.randn(2,3,64,96), torch.randn(2,1,64,96))
    with pytest.raises(ValueError, match='RGB3/SAR1'):
        model(encoders, torch.randn(2,4,64,64), torch.randn(2,1,64,64))
