import copy
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.m2dino_paper import PaperSpatialRoutes,PaperSpatialExpert,PaperGatedLateralModule,PAPER_REVISION
from rsbench_innovation.foundation import M2DINOInnovation


def test_internal_spatial_routes_execute_all_dilations_and_router_receives_gradients():
    torch.manual_seed(100)
    m=PaperSpatialRoutes(8)
    assert [x.dilation for x in m.branches]==[(1,1),(3,3),(5,5)]
    x=torch.randn(2,8,7,7,requires_grad=True)
    w=m.routing_weights(x)
    torch.testing.assert_close(w.sum(1),torch.ones(2,7,7))
    assert (w>0).all()
    actual=m(x)
    expected=sum(w[:,i:i+1]*branch(x) for i,branch in enumerate(m.branches))
    torch.testing.assert_close(actual,expected)
    actual.square().mean().backward()
    for branch in m.branches:
        assert branch.weight.grad is not None and branch.weight.grad.abs().sum()>0
    assert m.router[-1].weight.grad is not None and m.router[-1].weight.grad.abs().sum()>0


def test_glm_matches_paper_equations_and_two_gates_are_not_complementary():
    torch.manual_seed(100)
    m=PaperGatedLateralModule(16,32)
    assert sum(isinstance(x,nn.GroupNorm) for x in m.modules())==3
    a=torch.randn(2,16,8,8,requires_grad=True);b=torch.randn(2,32,4,4,requires_grad=True)
    with torch.no_grad():
        m.gate[-2].weight.zero_();m.gate[-2].bias.fill_(torch.logit(torch.tensor(.75)))
    lat=F.relu(m.lateral_norm(m.lateral_conv(a)))
    td=F.relu(m.topdown_norm(F.interpolate(b,size=(8,8),mode='bilinear',align_corners=False)))
    actual=m(a,b)
    torch.testing.assert_close(actual,.75*lat+.75*td)
    actual.square().mean().backward()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0


def test_corrected_m2_uses_six_paper_experts_and_two_paper_glms():
    m=M2DINOInnovation(7,{'image_size':256})
    assert m.metadata['implementation_revision']==PAPER_REVISION
    assert len(m.hm3e)==6
    assert all(isinstance(x.expert_spatial,PaperSpatialExpert) for x in m.hm3e)
    assert all(torch.count_nonzero(x.expert_spatial[-1].weight)==0 for x in m.hm3e)
    assert isinstance(m.gated_lat_17,PaperGatedLateralModule) and isinstance(m.gated_lat_11,PaperGatedLateralModule)


def test_old_source_variant_config_is_rejected_instead_of_silently_relabelled():
    import pytest,yaml
    from pathlib import Path
    from rsbench_innovation.model import validate_config
    root=Path(__file__).resolve().parents[1]
    cfg=yaml.safe_load((root/'configs/innovation/resnet18/whu/full/m2dino_r18_fpn64_seed100.yaml').read_text())
    validate_config(cfg)
    for variant in (None,'SOURCE_ONLY'):
        old=copy.deepcopy(cfg)
        if variant is None:old.pop('fusion_variant')
        else:old['fusion_variant']=variant
        with pytest.raises(ValueError,match='PAPER_SPATIAL_GLM_V1'):validate_config(old)
