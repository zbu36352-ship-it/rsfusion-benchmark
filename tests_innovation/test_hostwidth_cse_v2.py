"""Host-width contract and independent CMFNet CSE formula/gradient oracle."""
import copy
from pathlib import Path
import yaml
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.stage import CMXInnovation, ASAInnovation, PADInnovation
from rsbench_innovation.pyramid import CombinedSqueezeExcitation
from rsbench_innovation.model import validate_config, PROTOCOL

def cfg():
    path=Path(__file__).resolve().parents[1]/'configs/innovation/resnet18/pie/full/cmx_r18_fpn64_seed100.yaml'
    return yaml.safe_load(path.read_text())

@pytest.mark.parametrize('kind',[CMXInnovation,ASAInnovation,PADInnovation])
def test_stage_fusion_accepts_host_features_without_channel_adapters(kind):
    torch.set_num_threads(2)
    fusion=kind(6,{'image_size':64}).eval()
    assert fusion.native_widths==(64,128,256,512)
    for group in ('project_opt','project_sar','feedback_opt','feedback_sar','readout_project'):
        assert all(isinstance(layer,nn.Identity) for layer in getattr(fusion,group))
    if kind is CMXInnovation:
        assert fusion.native_heads==(1,2,4,8)
    for i,c in enumerate((64,128,256,512)):
        a,b=[torch.randn(2,c,2,3,requires_grad=True) for _ in range(2)]
        updated_a,updated_b,fused=fusion.interact(i,a,b)
        assert updated_a.shape==updated_b.shape==fused.shape==a.shape
        grads=torch.autograd.grad(fused.square().mean(),(a,b))
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)

def test_cse_matches_paper_independent_gates_and_input_parameter_gradients():
    torch.set_num_threads(2)
    cse=CombinedSqueezeExcitation(512).eval()
    reference=copy.deepcopy(cse)
    a,b=[torch.randn(2,512,3,5,requires_grad=True) for _ in range(2)]
    x,y=[v.detach().clone().requires_grad_() for v in (a,b)]
    # Direct Eq.8 oracle; do not call the production gates or forward.
    def gate(value,conv):
        return torch.sigmoid(F.conv2d(value.mean((2,3),keepdim=True),conv.weight,conv.bias))
    expected=x*gate(x,reference.opt_gate[1])+y*gate(y,reference.sar_gate[1])
    actual=cse(a,b)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    got=torch.autograd.grad(actual.square().mean(),(a,b,*cse.parameters()))
    want=torch.autograd.grad(expected.square().mean(),(x,y,*reference.parameters()))
    for g,w in zip(got,want):
        torch.testing.assert_close(g,w,rtol=2e-5,atol=1e-8)
    assert cse.opt_gate[1].weight.data_ptr()!=cse.sar_gate[1].weight.data_ptr()
    assert cse.opt_gate[1].weight.shape==(512,512,1,1)
    with torch.no_grad():
        cse.opt_gate[1].weight.zero_();cse.opt_gate[1].bias.fill_(-100)
        out=cse(a,b)
    torch.testing.assert_close(out,b*cse.sar_gate(b),rtol=0,atol=0)

def test_v1_recipe_and_wrong_widths_cannot_enter_v2():
    c=cfg()
    assert c['protocol_version']==PROTOCOL and c['fusion_interface_widths']==[64,128,256,512]
    for change in ({'protocol_version':'INNOVATION_R18_FPN64_V1'},
                   {'fusion_interface_widths':[64,128,320,512]},
                   {'fusion_interface_widths':None}):
        bad=copy.deepcopy(c);bad.update(change)
        with pytest.raises(ValueError):validate_config(bad)
