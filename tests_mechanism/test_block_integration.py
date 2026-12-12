"""Integrated real fixed Swin graph, not a surrogate backbone."""
import copy
import pytest
import torch
from torchvision.models.swin_transformer import ShiftedWindowAttention
from rsbench_mechanism.backbone import attention_with_delta
from rsbench_mechanism.block import QVLowRank
from rsbench_mechanism.model import build


def test_shifted_odd_spatial_qkv_delta_matches_real_weight_update_and_gradient():
    torch.set_num_threads(2)
    torch.manual_seed(44)
    native=ShiftedWindowAttention(32,[7,7],[3,3],4).double().eval()
    changed=copy.deepcopy(native)
    delta=QVLowRank(32,4,1).double()
    with torch.no_grad():
        delta.B.normal_(std=.1)
        q=delta.B[0]@delta.A[0]*delta.scaling
        v=delta.B[1]@delta.A[1]*delta.scaling
        changed.qkv.weight.add_(torch.cat([q,torch.zeros_like(q),v],0))
    x=torch.randn(2,8,11,32,dtype=torch.double,requires_grad=True)
    actual=attention_with_delta(native,x,delta(x))
    expected=changed(x)
    torch.testing.assert_close(actual,expected)
    ga=torch.autograd.grad(actual.square().sum(),x,retain_graph=True)[0]
    gb=torch.autograd.grad(expected.square().sum(),x)[0]
    torch.testing.assert_close(ga,gb)


@pytest.mark.parametrize('method,mechanism',[
    ('m2_hm3e_glm',{}),
    ('mobanet',{'code_variant':'released_dinov2_direct_prompt'}),
    ('mf_mmadapter',{}),('mf_mmlora',{})])
def test_full_fixed_swin_block_method_forward_backward(method,mechanism):
    torch.set_num_threads(2)
    model=build(dict(method=method,mechanism=mechanism,classes=7,purpose='graph_check',training_group='full'))
    optical=torch.randn(2,3,64,64);sar=torch.randn(2,1,64,64)
    target=torch.randint(0,7,(2,64,64))
    logits=model(optical,sar)
    assert logits.shape==(2,7,64,64)
    loss=model.loss_from_logits(logits,target);loss.backward()
    assert torch.isfinite(loss)
    grads=[p.grad for p in model.schedule.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(p.grad is not None for p in model.encoders.parameters())


def test_frozen_real_swin_hm3e_gradient_crosses_later_frozen_blocks():
    torch.set_num_threads(2)
    model=build(dict(method='m2_hm3e_glm',classes=7,purpose='graph_check',training_group='frozen'))
    logits=model(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    model.loss_from_logits(logits,torch.randint(0,7,(2,64,64))).backward()
    assert all(p.grad is None for p in model.encoders.parameters())
    assert model.schedule.hm3e['2'].expert_opt[-1].weight.grad is not None
    assert model.schedule.hm3e['11'].expert_aux[-1].weight.grad is not None
    assert torch.isfinite(model.schedule.hm3e['2'].expert_opt[-1].weight.grad).all()
