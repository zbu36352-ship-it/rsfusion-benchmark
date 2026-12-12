from pathlib import Path
import torch,yaml,pytest
from torch import nn
from rsbench_innovation.mambadiffusion import mambadiffusion_source,MambaDiffusionInnovation
from rsbench_innovation.model import validate_config
from rsbench_innovation.protocol import comparison_signature
ROOT=Path(__file__).resolve().parents[1]

def test_whu_mambadiffusion_matches_common_recipes():
    directory=ROOT/'configs/innovation/resnet18/whu/full'
    cfg=yaml.safe_load((directory/'mambadiffusion_r18_fpn64_seed100.yaml').read_text());validate_config(cfg)
    keys=('dataset','classes','normalization','label_map','manifests','seed','init_seed','epochs','microbatch','accumulation_steps','lr','weight_decay','grad_clip','amp','scheduler','optimizer','backbone_checkpoint','eval_mode','eval_tile_size')
    for method in ('refnet','mcanet','whfnet'):
        other=yaml.safe_load((directory/f'{method}_r18_fpn64_seed100.yaml').read_text())
        assert {k:cfg[k] for k in keys}=={k:other[k] for k in keys}
        assert comparison_signature(cfg)==comparison_signature(other)
    assert cfg['seed']==100 and cfg['microbatch']==16

def test_dcf_routes_control_parameters_across_modalities_but_keep_own_scan_inputs():
    torch.manual_seed(100);src=mambadiffusion_source()
    m=src.SS2D(d_model=4,d_state=1,ssm_ratio=2.,forward_type='fusev1_v05_noz',channel_first=False)
    recorded=[]
    class Capture:
        @staticmethod
        def apply(u,delta,A,B,C,*rest):
            recorded.append(tuple(x.detach().clone() for x in (u,delta,B,C)))
            return u
    a=torch.randn(1,8,3,4);b=torch.randn_like(a)
    m.forward_fuse(a,b,SelectiveScan=Capture,no_einsum=True)
    first=recorded[0];recorded.clear()
    m.forward_fuse(a,b+2,SelectiveScan=Capture,no_einsum=True)
    second=recorded[0]
    torch.testing.assert_close(first[0],second[0])
    for x,y in zip(first[1:],second[1:]):
        x=x.reshape(1,4,-1,12);y=y.reshape(1,4,-1,12)
        torch.testing.assert_close(x[:,:2],y[:,:2])
        assert not torch.allclose(x[:,2:],y[:,2:])

def test_ds_s4_retains_source_shared_z_gate_and_sum():
    src=mambadiffusion_source()
    m=src.SS2D(d_model=4,d_state=1,ssm_ratio=1.,d_conv=0,forward_type='fusev2_v05',channel_first=False)
    m.act=nn.Identity();m.out_proj_a=nn.Identity();m.out_proj_b=nn.Identity()
    m.forward_core=lambda x:x.permute(0,2,3,1)
    with torch.no_grad():
        m.in_proj_a.weight.copy_(torch.cat((torch.eye(4),torch.eye(4))))
        m.in_proj_b.weight.copy_(torch.cat((torch.eye(4),torch.eye(4))))
    a=torch.randn(2,3,3,4);b=torch.randn_like(a)
    left,right=m(a,b)
    torch.testing.assert_close(left,a*a+b*a)
    torch.testing.assert_close(right,b*a)

def test_source_fusion_depths_and_no_cpu_fallback():
    m=MambaDiffusionInnovation(7,{'image_size':256})
    assert [len(x) for x in m.dcf]==[2,2,2,2]
    assert [len(x) for x in m.ds_s4]==[2,2,4,2]
    assert [x.normalized_shape for x in m.norm_opt]==[(64,),(128,),(256,),(512,)]
    for stage in (*m.dcf,*m.ds_s4):
        for block in stage:
            assert not block.m_a.out_proj_b.weight.requires_grad
            assert not block.m_b.out_proj_b.weight.requires_grad
    with pytest.raises(RuntimeError,match='no CPU approximation'):
        m.forward_features(None,torch.zeros(2,3,64,64),torch.zeros(2,1,64,64))
