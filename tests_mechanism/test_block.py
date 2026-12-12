import copy
import pytest
import torch
from torch import nn
from rsbench_mechanism.block import BlockSchedule, MixedLowRank, QVLowRank, build_block
from rsbench_m.specialized import load_exact_component

torch.set_num_threads(2)
WIDTHS=(32,64,128,256)


def test_reject_cnn_and_unresolved_moba_variant():
    with pytest.raises(ValueError,match='ResNet'):
        build_block('mf_mmlora',WIDTHS,backbone='resnet18')
    with pytest.raises(ValueError,match='code_variant'):
        build_block('mobanet',WIDTHS,{})
    with pytest.raises(ValueError,match='MCRM'):
        build_block('mobanet',WIDTHS,dict(code_variant='released_dinov2_direct_prompt',mcrm=True))


def test_moba_exact_prompt_and_gate_parity():
    sched=build_block('mobanet',WIDTHS,dict(code_variant='released_dinov2_direct_prompt')).eval()
    a=torch.randn(2,32,5,7,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    p,q=sched.cpia[0](a.flatten(2).transpose(1,2),b.flatten(2).transpose(1,2),5,7)
    aa,bb=sched.before_stage(0,a,b)
    torch.testing.assert_close(aa,a+p.transpose(1,2).reshape_as(a))
    torch.testing.assert_close(bb,b+q.transpose(1,2).reshape_as(b))
    _,_,z=sched.after_stage(0,aa,bb)
    expected=sched.dgfm[0](aa.flatten(2).transpose(1,2),bb.flatten(2).transpose(1,2),5,7)
    torch.testing.assert_close(z,expected.transpose(1,2).reshape_as(a))
    z.square().mean().backward()
    assert a.grad is not None and b.grad is not None
    assert any(p.grad is not None for p in sched.cpia.parameters())


def test_hm3e_all_three_experts_execute_and_aux_grad():
    sched=build_block('m2_hm3e_glm',WIDTHS).train()
    assert tuple(int(x) for x in sched.hm3e)==(2,5,8,9,10,11)
    adapter=sched.hm3e['2']
    # Author zero-initializes expert output; set nonzero solely to inspect routing.
    for expert in (adapter.expert_opt,adapter.expert_aux,adapter.expert_spatial):
        nn.init.normal_(expert[-1].weight,std=.02)
    calls=[]
    handles=[m.register_forward_hook(lambda m,i,o:calls.append(m)) for m in (adapter.expert_opt,adapter.expert_aux,adapter.expert_spatial[1])]
    a=torch.randn(2,64,5,7,requires_grad=True); b=torch.randn_like(a,requires_grad=True)
    aa,bb=sched.after_mlp(1,0,2,a,b)
    expected=adapter(a.flatten(2).transpose(1,2),5,7,x_aux_token=b.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(a)
    torch.testing.assert_close(aa,expected)
    assert bb is b and len(calls)==6
    aa.square().mean().backward()
    assert b.grad is not None and torch.isfinite(b.grad).all()
    for h in handles:h.remove()


def test_m2_topdown_cross_scale_gradient_and_tasc_gate():
    sched=build_block('m2_hm3e_glm',WIDTHS,{'tasc_forward':True}).eval()
    a=[torch.randn(2,c,16//2**s,16//2**s,requires_grad=True) for s,c in enumerate(WIDTHS)]
    b=[torch.randn_like(x,requires_grad=True) for x in a]
    with pytest.raises(RuntimeError,match='set_inputs'):
        sched.readout(a,b,[None]*4)
    sar=torch.randn(2,1,64,64,requires_grad=True)
    sched.set_inputs(torch.randn(2,3,64,64),sar)
    z=sched.readout(a,b,[None]*4)
    assert [x.shape for x in z]==[x.shape for x in a]
    z[0].square().mean().backward()
    assert a[3].grad is not None and b[3].grad is not None
    assert sar.grad is not None
    sched.reset()
    assert sched._shallow is None


def test_mixed_mlp_author_output_and_input_gradient_parity():
    Author=load_exact_component('mfnet','Linear')
    author=Author(16,24,r=4,lora_alpha=11).double()
    ours=MixedLowRank(16,24,4).double()
    with torch.no_grad():
        author.weight.zero_();author.bias.zero_()
        author.lora_Bx.normal_();author.lora_By.normal_()
        author.lora_wx.fill_(.2);author.lora_wy.fill_(.7)
        for n,p in ours.named_parameters():p.copy_(getattr(author,n))
    x=torch.randn(2,3,16,dtype=torch.double,requires_grad=True)
    y=torch.randn_like(x,requires_grad=True)
    ao,bo=author(x,y); aa,bb=ours(x,y)
    torch.testing.assert_close(aa,ao);torch.testing.assert_close(bb,bo)
    ga=torch.autograd.grad((aa+bb).square().sum(),(x,y),retain_graph=True)
    gb=torch.autograd.grad((ao+bo).square().sum(),(x,y))
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b)


def test_qv_author_parity_k_zero_and_no_crossmodal_leak():
    Author=load_exact_component('mfnet','MergedLinear')
    author=Author(16,48,r=4,lora_alpha=3,enable_lora=[True,False,True]).double()
    a=QVLowRank(16,4,3).double(); b=QVLowRank(16,4,3).double()
    with torch.no_grad():
        author.weight.zero_();author.bias.zero_()
        author.lora_Bx.normal_();author.lora_By.normal_()
        for op,suffix in ((a,'x'),(b,'y')):
            op.A.copy_(getattr(author,'lora_A'+suffix).reshape(2,4,16))
            op.B.copy_(getattr(author,'lora_B'+suffix).reshape(2,16,4))
    x=torch.randn(2,5,16,dtype=torch.double,requires_grad=True)
    y=torch.randn_like(x,requires_grad=True)
    expected=author(x,y)
    for actual,ref in zip((a(x),b(y)),expected):
        torch.testing.assert_close(actual,ref)
        assert torch.equal(actual[...,16:32],torch.zeros_like(actual[...,16:32]))
    actual=(a(x),b(y))
    ga=torch.autograd.grad(sum(z.square().sum() for z in actual),(x,y),retain_graph=True)
    gb=torch.autograd.grad(sum(z.square().sum() for z in expected),(x,y),retain_graph=True)
    for za,zb in zip(ga,gb):torch.testing.assert_close(za,zb)
    assert torch.autograd.grad(a(x).sum(),y,allow_unused=True)[0] is None


def test_mmadapter_placement_exact_mixing_formula():
    sched=build_block('mf_mmadapter',WIDTHS).eval()
    a=torch.randn(2,32,5,7);b=torch.randn_like(a)
    aa,bb=sched.attention_output(0,0,0,a,b)
    torch.testing.assert_close(aa,sched.att_a[0](a.permute(0,2,3,1)).permute(0,3,1,2))
    x=a.permute(0,2,3,1);y=b.permute(0,2,3,1)
    native_a=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Dropout(0),nn.Linear(128,32),nn.Dropout(0))
    native_b=copy.deepcopy(native_a)
    oa,ob=sched.mlp_pair(0,0,0,x,y,native_a,native_b)
    da=sched.mlp_a[0](x);db=sched.mlp_b[0](y)
    torch.testing.assert_close(oa,native_a(x)+.5*da+.5*db)
    torch.testing.assert_close(ob,native_b(y)+.5*da+.5*db)
    assert oa.shape==x.shape


def test_lora_frozen_native_mlp_still_propagates_adapter_gradients():
    sched=build_block('mf_mmlora',WIDTHS).eval()
    native=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Dropout(0),nn.Linear(128,32),nn.Dropout(0))
    for p in native.parameters():p.requires_grad_(False)
    x=torch.randn(2,4,4,32,requires_grad=True); y=torch.randn_like(x,requires_grad=True)
    aa,bb=sched.mlp_pair(0,0,0,x,y,native,native)
    (aa.square().mean()+bb.square().mean()).backward()
    assert all(p.grad is None for p in native.parameters())
    assert sched.lin1[0].lora_Bx.grad is not None
    assert sched.lin2[0].lora_By.grad is not None
    assert x.grad is not None and y.grad is not None
