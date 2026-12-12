from pathlib import Path
import json
import pytest
import torch
from rsbench_m.specialized import preflight, build, source_integrity, StrictReproductionBlocked, load_exact_component

@pytest.mark.parametrize('method',['mcf_mamba','msfmamba','m3amba','m2_dino','mobanet','mfnet'])
def test_pinned_source_untouched(method):
    result=source_integrity(method)
    assert result['checked_files']>10
    assert not result['failures']

@pytest.mark.parametrize('method',['mcf_mamba','msfmamba','m3amba','mobanet','mfnet'])
def test_missing_prerequisites_fail_closed(method):
    report=preflight(method,{})
    assert report['blockers']
    assert report['benchmark_ready'] is False
    with pytest.raises(StrictReproductionBlocked):build(method,{})

def test_m2dino_no_silent_random_pretrained_fallback():
    report=preflight('m2_dino',{'weights':'/definitely/missing.pth'})
    assert any('checkpoint absent' in x for x in report['blockers'])
    with pytest.raises(StrictReproductionBlocked):build('m2_dino',{})

def test_m2_hm3e_dense_experts_cls_and_gradients():
    torch.manual_seed(2026)
    cls=load_exact_component('m2_dino','HM3EAdapter');m=cls(dim=32,rank=8)
    # The paper adapter's zero last layers suppress router gradients at init.
    # Nonzero update mimics a later optimizer state and verifies every expert.
    for expert in [m.expert_opt,m.expert_aux,m.expert_spatial]:
        torch.nn.init.normal_(expert[-1].weight,std=.01)
    x=torch.randn(2,17,32,requires_grad=True);a=torch.randn_like(x,requires_grad=True)
    weights=m.router(x)
    assert torch.all(weights>0)
    torch.testing.assert_close(weights.sum(-1),torch.ones(2,17))
    y=m(x,4,4,a); assert y.shape==x.shape
    y.square().mean().backward()
    for p in [m.router.gate[-1].weight,m.expert_opt[-1].weight,m.expert_aux[-1].weight,m.expert_spatial[-1].weight]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0

def test_m2_glm_is_independent_sigmoid_not_softmax():
    cls=load_exact_component('m2_dino','GatedLateralModule');m=cls(8,4)
    with torch.no_grad():m.gate[0].weight.zero_();m.gate[0].bias.fill_(1.)
    a=torch.randn(2,8,8,8);b=torch.randn(2,4,4,4)
    lat=m.lateral_conv(a);up=torch.nn.functional.interpolate(b,size=(8,8),mode='nearest')
    expected=torch.sigmoid(torch.tensor(1.))*(lat+up)
    torch.testing.assert_close(m(a,b),expected)

def test_m2_native_loss_all_terms_have_gradients():
    cls=load_exact_component('m2_dino','M2DINOSegmentationLoss');m=cls()
    x=torch.randn(2,4,16,16,requires_grad=True);target=torch.randint(4,(2,16,16));target[:,0,0]=255
    expected=m.ce(x,target)+m.dice(x,target)+.5*m.boundary(x,target)
    loss=m(x,target);torch.testing.assert_close(loss,expected);loss.backward()
    assert torch.isfinite(x.grad).all()

def test_moba_prompt_and_dgfm_exact_identity_initialization():
    cpia=load_exact_component('mobanet','CPIABlock')(32,.25)
    gate=load_exact_component('mobanet','BoundaryAwareGatedFusionBlock')(32)
    x=torch.randn(2,16,32,requires_grad=True);y=torch.randn_like(x,requires_grad=True)
    a,b=cpia(x,y,4,4);assert a.shape==b.shape==x.shape
    torch.testing.assert_close(gate(x,y,4,4),(x+y)/2)
    (a.square().mean()+b.square().mean()+gate(x,y,4,4).square().mean()).backward()
    assert torch.isfinite(x.grad).all()

def test_moba_mcrc_changes_one_modality_per_selected_sample():
    import random
    random.seed(2026);torch.manual_seed(2026)
    fn=load_exact_component('mobanet','apply_mcrc_mask')
    x=torch.ones(8,3,32,32);y=torch.ones(8,32,32)
    a,b=fn(x,y,ratio=.5,num_blocks=1)
    changed_x=(a==0).flatten(1).any(1);changed_y=(b==0).flatten(1).any(1)
    assert (changed_x|changed_y).sum()==4
    assert not (changed_x & changed_y).any()

def test_mfnet_native_mixed_lora_has_no_standard_scaling():
    cls=load_exact_component('mfnet','Linear');m=cls(8,6,r=2,lora_alpha=1,bias=True)
    with torch.no_grad():
        m.lora_Bx.normal_();m.lora_By.normal_();m.lora_wx.fill_(.2);m.lora_wy.fill_(.7)
    x=torch.randn(2,4,8,requires_grad=True);y=torch.randn_like(x,requires_grad=True)
    bx=torch.nn.functional.linear(x,m.weight,m.bias);by=torch.nn.functional.linear(y,m.weight,m.bias)
    lx=x@m.lora_Ax.T@m.lora_Bx.T;ly=y@m.lora_Ay.T@m.lora_By.T
    a,b=m(x,y)
    torch.testing.assert_close(a,bx+.2*lx+.8*ly);torch.testing.assert_close(b,by+.7*ly+.3*lx)
    (a.square().mean()+b.square().mean()).backward()
    assert not m.weight.requires_grad
    assert m.lora_Bx.grad.abs().sum()>0 and m.lora_By.grad.abs().sum()>0


def test_moba_native_hard_pixel_loss_empty_set_is_safe():
    cls=load_exact_component('mobanet','CrossEntropy2d_ignore');m=cls()
    x=torch.randn(2,4,8,8,requires_grad=True);empty=torch.full((2,8,8),255)
    loss=m(x,empty);assert loss.item()==0.0;loss.backward();assert x.grad.abs().sum()==0
    target=torch.randint(4,(2,8,8));target[:,0]=255
    torch.testing.assert_close(m(x,target),torch.nn.functional.cross_entropy(x,target,ignore_index=255))
