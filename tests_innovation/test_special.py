import copy
import random
import ast
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.special import (
    MultiSenseInnovation,BeyondInnovation,MoBaInnovation,
    multisense_source,moba_source,VirtualFusionStage,_tokens,_map,
    _compile_nodes,ROOT)
from rsbench_mechanism.backbone import EncoderPair,state_hash

torch.set_num_threads(2)

def host():
    return EncoderPair('resnet18',2026,None,True)

@pytest.mark.parametrize('kind',[MultiSenseInnovation,BeyondInnovation,MoBaInnovation])
def test_special_full_pyramid_both_modalities_gradients_no_original_heads(kind):
    enc=host();before=copy.deepcopy(enc.initial_hashes)
    fusion=kind(6,{'image_size':64,'mcrm_ratio':1.0})
    assert before=={'opt':state_hash(enc.opt),'sar':state_hash(enc.sar)}
    fusion.eval();enc.eval()
    a=torch.randn(2,3,64,64,requires_grad=True);b=torch.randn(2,1,64,64,requires_grad=True)
    if kind is MoBaInnovation:
        # Author zero-up init needs a prior update before prompt paths activate.
        with torch.no_grad():
            for adapter in [*fusion.adapters_opt,*fusion.adapters_sar]:
                adapter.D_fc2.weight.normal_(std=.01)
    out=fusion.forward_features(enc,a,b)
    assert [tuple(x.shape) for x in out]==[(2,64,16,16),(2,128,8,8),(2,256,4,4),(2,512,2,2)]
    sum(x.square().mean() for x in out).backward()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fusion.parameters())
    assert not any('classifier' in n or 'decoder' in n or 'aux_head' in n for n,_ in fusion.named_modules())
    assert fusion.training_auxiliaries=={}
    assert fusion.metadata['retained'] and fusion.metadata['limitations']

def test_multisense_exact_amm_output_input_and_parameter_gradients():
    source=multisense_source()
    model=MultiSenseInnovation(6,{'image_size':64}).eval()
    native=source.AMM(64,96,n_branch=2,offset_scale=8,patch_size=4,n_heads=4,fuse_drop=.1,qkv_bias=True).eval()
    native.load_state_dict(model.match.state_dict(),strict=True)
    a=torch.randn(2,64,64,64,requires_grad=True);b=a.detach().clone().requires_grad_()
    left=model.match(a);right=native(b)
    for x,y in zip(left,right):torch.testing.assert_close(x,y,rtol=0,atol=0)
    left[0].square().mean().backward();right[0].square().mean().backward()
    torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    for (n,p),(m,q) in zip(model.match.named_parameters(),native.named_parameters()):
        assert n==m
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)

def test_multisense_feature_gate_equals_source_before_classification():
    source=multisense_source()
    namespace=dict(source.original_namespace)
    text=(ROOT/'third_party_innovation/multisense/model/decode_gate/decode_gate_layers.py').read_text()
    _compile_nodes(text,['Spatial_attention','Dw_spatial_attention'],namespace,'original_gate_parts')
    text=(ROOT/'third_party_innovation/multisense/model/decode_gate/Build_decode_gate.py').read_text()
    _compile_nodes(text,['Build_decode_gate'],namespace,'original_complete_gate')
    src=namespace['Build_decode_gate'](64,6,'BN',nn.ReLU,head_chans=32,chan_ratio=8,chan_attn_type='SE',en_chans=32).eval()
    adapt=MultiSenseInnovation(6,{'image_size':64}).eval().feature_gate
    keep={n:t for n,t in src.state_dict().items() if not n.startswith('out.')}
    adapt.load_state_dict(keep,strict=True)
    src.out=nn.Identity()
    bypass=torch.randn(2,32,64,64);feature=torch.randn(2,64,16,16)
    expected=src(bypass,feature)
    actual=F.interpolate(adapt(bypass,feature),scale_factor=4,mode='bilinear',align_corners=True)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert not hasattr(adapt,'out')

def test_beyond_virtual_formula_and_history_innovation():
    stage=VirtualFusionStage(64,128,True).eval()
    previous=torch.randn(2,64,16,16,requires_grad=True)
    a=torch.randn(2,128,8,8,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    expected=stage.residual(torch.cat([stage.align(previous),a,b],1))+(a+b)/2
    actual=stage(previous,a,b)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.square().mean().backward()
    assert previous.grad.abs().sum()>0 and a.grad.abs().sum()>0 and b.grad.abs().sum()>0

def test_moba_paper_prompt_bottleneck_equation_and_exact_dgfm():
    fusion=MoBaInnovation(6,{'image_size':64,'mcrm_ratio':1.0}).eval()
    at=torch.randn(2,16,64,requires_grad=True);bt=torch.randn(2,16,64,requires_grad=True)
    generator=fusion.prompts[0];adapter=fusion.adapters_opt[0]
    with torch.no_grad():adapter.D_fc2.weight.normal_(std=.01)
    z=generator.U_fc1(generator.P_fc2(torch.cat([generator.D_fc1(at),generator.D_fc2(bt)],-1)))
    pa,pb=generator(at,bt,4,4)
    torch.testing.assert_close(pa,z+z*generator.tfts_gamma_rgb+generator.tfts_beta_rgb)
    expected=at+adapter.D_fc2(F.relu(adapter.D_fc1(at)+adapter.D_fc_prompt(pa)))
    actual=adapter(at,pa)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.square().mean().backward()
    assert bt.grad.abs().sum()>0
    source=moba_source()
    gate=source.BoundaryAwareGatedFusionBlock(64,.25).eval()
    gate.load_state_dict(fusion.gates[0].state_dict())
    x,y=torch.randn(2,16,64),torch.randn(2,16,64)
    torch.testing.assert_close(gate(x,y,4,4),fusion.gates[0](x,y,4,4),rtol=0,atol=0)

def test_moba_mcrm_both_modalities_and_caller_inputs_immutable():
    fusion=MoBaInnovation(6,{'image_size':64,'mcrm_ratio':1.0}).train()
    a=torch.ones(2,3,64,64);b=torch.ones(2,1,64,64)
    # Exact source masking recipe at B2 ratio1 selects one sample per modality.
    random.seed(2026);torch.manual_seed(2026)
    aa,bb=fusion._mask(a.clone(),b.clone(),ratio=1,num_blocks=1,block_scale=(.1,.3),aspect_ratio=(.5,2))
    masked_a=(aa==0).flatten(1).any(1);masked_b=(bb==0).flatten(1).any(1)
    assert masked_a.sum()==1 and masked_b.sum()==1 and not (masked_a & masked_b).any()
    fusion.forward_features(host(),a,b)
    assert torch.equal(a,torch.ones_like(a)) and torch.equal(b,torch.ones_like(b))
    assert set(fusion.training_auxiliaries)=={'opt','sar'}
    assert len(fusion.training_auxiliaries['opt'])==4
    fusion.eval();fusion.forward_features(host().eval(),a,b)
    assert fusion.training_auxiliaries=={}
    too_small=MoBaInnovation(6,{'image_size':64,'mcrm_ratio':.25}).train()
    with pytest.raises(ValueError,match='MCRM requires'):too_small.forward_features(host(),a,b)

