import copy
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_mechanism_v2.stage import build_stage, ASAConvModule, asa_source, ChannelLayerNorm
from rsbench_m.interaction import module_source


@pytest.mark.parametrize('method', ['cmx', 'asanet', 'sa_gate', 'pad_reg'])
def test_author_kernel_output_and_input_gradients(method):
    torch.manual_seed(62)
    schedule = build_stage(method, [32]*4, {}).eval()
    a, b = torch.randn(2,32,4,4,requires_grad=True), torch.randn(2,32,4,4,requires_grad=True)
    ref_a, ref_b = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    if method in ('cmx', 'asanet'):
        source = asa_source() if method == 'asanet' else module_source('cmx')
        rect = source.SFM(32) if method == 'asanet' else source.FeatureRectifyModule(32, reduction=1)
        fuse = source.CFM(32) if method == 'asanet' else source.FeatureFusionModule(32,reduction=1,num_heads=1,norm_layer=nn.BatchNorm2d)
        rect.load_state_dict(schedule.rectify[0].state_dict()); rect.eval()
        fuse.load_state_dict(schedule.fuse[0].state_dict()); fuse.eval()
        if method == 'cmx':
            ref_a_norm = F.layer_norm(ref_a.permute(0,2,3,1), (32,), schedule.norm_opt[0].weight, schedule.norm_opt[0].bias,1e-6).permute(0,3,1,2)
            ref_b_norm = F.layer_norm(ref_b.permute(0,2,3,1), (32,), schedule.norm_sar[0].weight, schedule.norm_sar[0].bias,1e-6).permute(0,3,1,2)
            aa, bb = rect(ref_a_norm,ref_b_norm)
        else:
            aa, bb = rect(ref_a,ref_b)
        if method == 'asanet':
            aa = F.layer_norm(aa.permute(0,2,3,1), (32,), schedule.norm_opt[0].weight, schedule.norm_opt[0].bias,1e-6).permute(0,3,1,2)
            bb = F.layer_norm(bb.permute(0,2,3,1), (32,), schedule.norm_sar[0].weight, schedule.norm_sar[0].bias,1e-6).permute(0,3,1,2)
        expected = aa, bb, fuse(aa,bb)
    elif method == 'sa_gate':
        ref = module_source('sa_gate').SAGate(32,32,reduction=16).eval()
        ref.load_state_dict(schedule.fuse[0].state_dict())
        (aa, bb), z = ref([ref_a,ref_b]); expected = aa,bb,z
    else:
        ref = module_source('pad').PAD_module(32,penalty_weight=.1).eval()
        ref.load_state_dict(schedule.fuse[0].state_dict())
        ref_a_norm = F.layer_norm(ref_a.permute(0,2,3,1), (32,), schedule.norm_opt[0].weight, schedule.norm_opt[0].bias,1e-6).permute(0,3,1,2)
        ref_b_norm = F.layer_norm(ref_b.permute(0,2,3,1), (32,), schedule.norm_sar[0].weight, schedule.norm_sar[0].bias,1e-6).permute(0,3,1,2)
        expected = ref_a_norm,ref_b_norm,ref(ref_a_norm,ref_b_norm)
    actual = schedule.after_stage(0,a,b)
    for x,y in zip(actual,expected): torch.testing.assert_close(x,y)
    la = sum(x.square().mean() for x in actual)
    lr = sum(x.square().mean() for x in expected)
    if method == 'pad_reg':
        la = la + sum(schedule.regularizers.values()); lr = lr + ref.penalty_loss
    ga = torch.autograd.grad(la,(a,b)); gr = torch.autograd.grad(lr,(ref_a,ref_b))
    for x,y in zip(ga,gr): torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)


def test_asa_conv_subset_matches_functional_and_init_contract():
    for norm,act in [(dict(type='BN'),None),(None,dict(type='ReLU6'))]:
        layer=ASAConvModule(8,16,1,norm_cfg=norm,act_cfg=act).eval()
        x=torch.randn(2,8,3,3,requires_grad=True)
        expected=F.conv2d(x,layer.conv.weight,layer.conv.bias)
        assert (layer.conv.bias is None)==bool(norm)
        if norm:
            expected=F.batch_norm(expected,layer.bn.running_mean,layer.bn.running_var,
                                  layer.bn.weight,layer.bn.bias,False,.1,1e-5)
        if act: expected=F.relu6(expected)
        torch.testing.assert_close(layer(x),expected)
    with pytest.raises(ValueError): ASAConvModule(8,8,1,norm_cfg={'type':'LN'})


def test_asa_feedback_off_preserves_norm_and_cfm_channel_softmax():
    schedule=build_stage('asanet',[32]*4,dict(feedback=False)).eval()
    a,b=torch.randn(2,32,4,4)+3,torch.randn(2,32,4,4)-2
    aa,bb,z=schedule.after_stage(0,a,b)
    torch.testing.assert_close(aa,schedule.norm_opt[0](a))
    torch.testing.assert_close(bb,schedule.norm_sar[0](b))
    assert not torch.equal(aa,a)
    ra,rb=schedule.rectify[0](a,b)
    torch.testing.assert_close(z,schedule.fuse[0](schedule.norm_opt[0](ra),schedule.norm_sar[0](rb)))


@pytest.mark.parametrize('method',['pad_struct','pad_reg'])
def test_pad_no_feedback_source_penalty_reset(method):
    schedule=build_stage(method,[32]*4,{}).eval()
    a,b=torch.randn(2,32,4,4),torch.randn(2,32,4,4)
    for stage in range(4):
        aa,bb,z=schedule.after_stage(stage,a,b)
        torch.testing.assert_close(aa,schedule.norm_opt[stage](a))
        torch.testing.assert_close(bb,schedule.norm_sar[stage](b))
    if method=='pad_reg':
        assert len(schedule.regularizers)==4
        torch.testing.assert_close(sum(schedule.regularizers.values()),sum(m.penalty_loss for m in schedule.fuse))
        assert all(m.penalty_weight==.1 for m in schedule.fuse)
    else: assert schedule.regularizers=={}
    schedule.reset(); assert schedule.regularizers=={}
    with pytest.raises(ValueError): build_stage(method,[32]*4,dict(feedback=True))


def test_pad_cpu_autocast_fp32_island_is_finite():
    schedule=build_stage('pad_reg',[32]*4,{}).eval()
    a=torch.randn(2,32,4,4,dtype=torch.bfloat16,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16): aa,bb,z=schedule.after_stage(0,a,b)
    assert z.dtype==torch.bfloat16 and schedule.regularizers['pad_penalty_stage0'].dtype==torch.float32
    loss=z.float().square().mean()+sum(schedule.regularizers.values())
    loss.backward(); assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


@pytest.mark.parametrize('widths',[[64,128,256,512],[96,192,384,768]])
def test_host_widths_supported_and_identity_before_stage(widths):
    schedule=build_stage('cmx',widths,{})
    assert schedule.metadata['fusion_heads']==[1,2,4,8]
    assert schedule.metadata['source_identity']
    a,b=torch.randn(2,3,4,4),torch.randn(2,3,4,4)
    aa,bb=schedule.before_stage(0,a,b); assert aa is a and bb is b
    z=[torch.ones(1)]*4; assert schedule.readout([],[],z) is z
    assert build_stage('not_stage',widths,{}) is None
@pytest.mark.parametrize('method', ['cmx','sa_gate'])
def test_feedback_switch_does_not_change_fusion_readout(method):
    torch.manual_seed(113)
    active=build_stage(method,[32]*4,{}).eval()
    bypass=build_stage(method,[32]*4,dict(feedback=False)).eval()
    bypass.load_state_dict(active.state_dict())
    a,b=torch.randn(2,32,4,4),torch.randn(2,32,4,4)
    aa,bb,z=active.after_stage(0,a,b)
    xa,xb,z_off=bypass.after_stage(0,a,b)
    if method == 'cmx':
        torch.testing.assert_close(xa,active.norm_opt[0](a))
        torch.testing.assert_close(xb,active.norm_sar[0](b))
    else:
        assert xa is a and xb is b
    assert not torch.equal(aa,a) and not torch.equal(bb,b)
    torch.testing.assert_close(z,z_off)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_pad_cuda_amp_fp32_fft_island():
    schedule=build_stage('pad_reg',[32]*4,{}).cuda().train()
    a=torch.randn(2,32,8,8,device='cuda',requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    seen=[]
    handle=schedule.fuse[0].register_forward_pre_hook(lambda module,args:seen.append(args[0].dtype))
    with torch.autocast('cuda',dtype=torch.float16):
        aa,bb,z=schedule.after_stage(0,a,b)
        loss=z.square().mean()+sum(schedule.regularizers.values())
    handle.remove()
    loss.backward()
    assert seen==[torch.float32]
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()

@pytest.mark.parametrize('method', ['cmx','pad_struct','pad_reg','mean_ln'])
def test_v2_independent_affine_norm_order_and_propagation(method):
    schedule=build_stage(method,[32]*4,{}).eval()
    with torch.no_grad():
        schedule.norm_opt[0].weight.copy_(torch.linspace(.5,1.5,32))
        schedule.norm_opt[0].bias.copy_(torch.linspace(-.4,.4,32))
        schedule.norm_sar[0].weight.copy_(torch.linspace(1.7,.7,32))
        schedule.norm_sar[0].bias.fill_(.3)
    a,b=torch.randn(2,32,4,4)+4,torch.randn(2,32,4,4)-5
    na,nb=schedule.norm_opt[0](a),schedule.norm_sar[0](b)
    seen=[]
    operator=schedule.rectify[0] if method=='cmx' else schedule.fuse[0] if method.startswith('pad') else None
    hook=operator.register_forward_pre_hook(lambda module,args: seen.extend(args)) if operator is not None else None
    aa,bb,z=schedule.after_stage(0,a,b)
    if hook is not None: hook.remove()
    if seen:
        torch.testing.assert_close(seen[0],na)
        torch.testing.assert_close(seen[1],nb)
    if method=='cmx':
        ra,rb=schedule.rectify[0](na,nb)
        torch.testing.assert_close(aa,ra);torch.testing.assert_close(bb,rb)
    else:
        torch.testing.assert_close(aa,na);torch.testing.assert_close(bb,nb)
    if method=='mean_ln': torch.testing.assert_close(z,(na+nb)*.5)
    assert schedule.norm_opt[0].weight.data_ptr()!=schedule.norm_sar[0].weight.data_ptr()
    assert schedule.norm_opt[0].eps==schedule.norm_sar[0].eps==1e-6
    assert schedule.metadata['implementation_version']==2


def test_mean_ln_has_norm_parameters_and_backward_through_streams_and_readout():
    schedule=build_stage('mean_ln',[32]*4,{})
    a=torch.randn(2,32,4,4,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    aa,bb,z=schedule.after_stage(0,a,b)
    (aa.square().mean()+bb.square().mean()+z.square().mean()).backward()
    for x in (a.grad,b.grad,schedule.norm_opt[0].weight.grad,schedule.norm_sar[0].weight.grad):
        assert x is not None and torch.isfinite(x).all() and x.abs().sum()>0
    assert len(schedule.rectify)==len(schedule.fuse)==0
    with pytest.raises(ValueError): build_stage('mean_ln',[32]*4,{'feedback':True})
