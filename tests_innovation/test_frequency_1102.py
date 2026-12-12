"""Independent author parity, feedback topology, host contract and cost formula checks."""
import copy, math
from pathlib import Path
import pytest,torch,yaml
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.frequency_1102 import declarations,MSFFDWT,wavelets,exact_attention,VARIANTS,STEFrequencyModule
from rsbench_innovation.model import build,validate_config
from rsbench_innovation.flops_ops import Counter
from types import MethodType
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

def recipe(name,dataset='whu'):
    return yaml.safe_load((ROOT/f'configs/innovation/resnet18/{dataset}/full/{name}_r18_fpn64_seed100.yaml').read_text())

@pytest.mark.parametrize('dataset',['whu','potsdam'])
@pytest.mark.parametrize('name',list(VARIANTS))
def test_common_recipes(name,dataset):
    c=recipe(name,dataset);validate_config(c)
    assert (c['microbatch'],c['accumulation_steps'],c['seed'],c['init_seed'],c['epochs'])==(16,1,100,100,100)
    assert (c['classes'],c['sar_channels'],c['head'])==((7 if dataset=='whu' else 6),1,'fpn64')
    c.pop('fusion_variant')
    with pytest.raises(ValueError):validate_config(c)

@pytest.mark.parametrize('cross',[False,True])
def test_fdmf_chunked_dense_attention_matches_author_values_and_gradients(cross):
    src=declarations('fdmfnet','models/attention.py',{'SelfAttention','CrossAttention'})
    original=(src.CrossAttention if cross else src.SelfAttention)(dim=16,num_heads=2,qkv_bias=True).double().eval()
    port=copy.deepcopy(original);port.forward=MethodType(exact_attention,port)
    x=torch.randn(2,301,16,dtype=torch.float64,requires_grad=True);x2=x.detach().clone().requires_grad_()
    y=torch.randn(2,301,16,dtype=torch.float64,requires_grad=True);y2=y.detach().clone().requires_grad_()
    a=original(x,y) if cross else original(x);b=port(x2,y2) if cross else port(x2)
    torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-11)
    a.square().sum().backward();b.square().sum().backward()
    torch.testing.assert_close(x.grad,x2.grad,rtol=1e-9,atol=1e-10)
    if cross:torch.testing.assert_close(y.grad,y2.grad,rtol=1e-9,atol=1e-10)
    for pa,pb in zip(original.parameters(),port.parameters()):torch.testing.assert_close(pa.grad,pb.grad,rtol=1e-9,atol=1e-10)


@pytest.mark.parametrize('shape',[(1,4,8,8),(2,4,9,11),(2,4,16,12)])
@pytest.mark.parametrize('training',[False,True])
def test_fdmf_ste_preserves_source_hard_fft_forward(shape,training):
    torch.manual_seed(100)
    src=declarations('fdmfnet','models/frequency_modules.py',{'FrequencyModule'}).FrequencyModule(4).double()
    port=STEFrequencyModule(copy.deepcopy(src)).double().train(training)
    assert set(port.state_dict())==set(src.state_dict())
    x=torch.randn(shape,dtype=torch.double,requires_grad=True)
    for alpha_h,alpha_w in ((.5,.5),(0.,1.),(-5.,5.)):
        with torch.no_grad():
            src.alpha_h.fill_(alpha_h);src.alpha_w.fill_(alpha_w)
            port.alpha_h.fill_(alpha_h);port.alpha_w.fill_(alpha_w)
        actual=port(x);expected=src(x)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
        mask=port.frequency_mask(port.conv1(x))
        assert ((mask.detach()==0)|(mask.detach()==1)).all()
        if not training:assert not mask.requires_grad


def test_fdmf_ste_backward_matches_declared_soft_rectangle_and_updates_boundaries():
    torch.manual_seed(100)
    src=declarations('fdmfnet','models/frequency_modules.py',{'FrequencyModule'}).FrequencyModule(4).double()
    m=STEFrequencyModule(src).double().train()
    x=torch.randn(2,4,9,11,dtype=torch.double,requires_grad=True)
    prediction=m.rate_conv(F.adaptive_avg_pool2d(x,1)).sigmoid()
    rh=4*(m.alpha_h*prediction[:,0]+(1-m.alpha_h)*prediction[:,1])
    rw=5*(m.alpha_w*prediction[:,0]+(1-m.alpha_w)*prediction[:,1])
    # Independent per-sample 1D windows; match the specified surrogate, not
    # numerical differentiation of the deliberately discontinuous hard mask.
    rows=torch.arange(9,dtype=x.dtype);cols=torch.arange(11,dtype=x.dtype)
    reference=[]
    for i in range(2):
        vy=torch.sigmoid(rows-(4-rh[i].squeeze()-.5))*torch.sigmoid(4+rh[i].squeeze()-.5-rows)
        vx=torch.sigmoid(cols-(5-rw[i].squeeze()-.5))*torch.sigmoid(5+rw[i].squeeze()-.5-cols)
        reference.append((vy[:,None]*vx[None,:]).expand(4,-1,-1))
    soft=torch.stack(reference)
    upstream=torch.randn_like(x)
    args=(x,m.alpha_h,m.alpha_w,*m.rate_conv.parameters())
    ga=torch.autograd.grad((m.frequency_mask(x)*upstream).sum(),args,retain_graph=True)
    gb=torch.autograd.grad((soft*upstream).sum(),args)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
    optimizer=torch.optim.SGD(m.parameters(),lr=.01)
    before={n:p.detach().clone() for n,p in m.named_parameters() if 'rate_conv' in n or n.startswith('alpha_')}
    high,low=m(x)
    (high.square().mean()+.37*low.square().mean()).backward()
    for n,p in m.named_parameters():
        if n in before:assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    optimizer.step()
    assert all(not torch.equal(before[n],p.detach()) for n,p in m.named_parameters() if n in before)


def test_fdmf_retired_nondifferentiable_variant_is_rejected():
    cfg=recipe('fdmfnet');cfg['fusion_variant']='AUTHOR_FFT_FS_FEEDBACK_MI_V1'
    with pytest.raises(ValueError):validate_config(cfg)

def test_msff_db3_device_port_matches_author_values_and_all_active_gradients():
    DWT,IDWT=wavelets()
    # Only hardcoded CUDA allocation is neutralized in this independent author oracle.
    class CpuAnalysis(DWT):
        def cuda(self,*args,**kwargs):return self
    class CpuSynthesis(IDWT):
        def cuda(self,*args,**kwargs):return self
    cls=declarations('msffnet','wave_branch.py',{'DWT'},{'DWTForward':CpuAnalysis,'DWTInverse':CpuSynthesis}).DWT
    original=cls(1,kernel_size=9);port=MSFFDWT(copy.deepcopy(original))
    x=torch.randn(2,1,16,64,requires_grad=True);y=x.detach().clone().requires_grad_()
    a=original(x);b=port(y);torch.testing.assert_close(a,b)
    a.square().mean().backward();b.square().mean().backward();torch.testing.assert_close(x.grad,y.grad)
    for n in ('conv1','conv5','conv7','conv9'):torch.testing.assert_close(getattr(original,n).weight.grad,getattr(port,n).weight.grad)
    assert original.conv_cat.weight.grad is None

def test_aff_full_source_feature_decoder_and_both_wavelet_gates_retained():
    m=build(recipe('affnet')).eval();a=torch.randn(1,3,256,256);b=torch.randn(1,1,256,256)
    from rsbench_innovation.five_1031 import features
    with torch.no_grad():
        left,right=features(m.encoders,a,b);p=[f(x,y) for f,x,y in zip(m.fusion.fuse,left,right)]
        _,_,details=m.fusion.extract(a)
        d=m.fusion.decoder;d.segmentation_head=nn.Identity()
        captured={};handles=[getattr(d,'b'+str(i)).register_forward_hook(lambda module,args,out,i=i:captured.__setitem__(i,out.clone())) for i in (1,2,3,4)]
        d(*p,details,256,256)
        for h in handles:h.remove()
        del d.segmentation_head
        actual=m.fusion.forward_features(m.encoders,a,b)
        for i,out in enumerate(actual):torch.testing.assert_close(out,m.fusion.project[i](captured[i+1]))
        _,yh,details=m.fusion.extract(a);recon=m.fusion.reconstruct((m.fusion.extract(a)[0],yh));torch.testing.assert_close(recon,a,atol=1e-6,rtol=1e-5)
    assert set(details)=={'1_4','1_8','1_16'}
    assert d.wave_fuse_8.align_conv.in_channels==d.wave_fuse_4.align_conv.in_channels==9


def test_aff_l1_reconstruction_alone_trains_fusion_and_sda_not_fixed_input():
    torch.manual_seed(100)
    cfg=recipe('affnet');m=build(cfg).train()
    a=torch.randn(2,3,256,256);b=torch.randn(2,1,256,256)
    m(a,b)
    fusion=m.fusion
    assert set(fusion.regularizers)=={'vis_wavelet_reconstruction_l1'}
    assert fusion.reconstruction.shape==a.shape and fusion.reconstruction.requires_grad
    norm=cfg['normalization']['opt']
    target=a*torch.tensor(norm['std']).reshape(1,3,1,1)+torch.tensor(norm['mean']).reshape(1,3,1,1)
    expected=.1*F.l1_loss(fusion.reconstruction,target,reduction='sum')/(2*256*256)
    torch.testing.assert_close(m.aux_loss,expected)
    # No CE in this backward: demonstrate that reconstruction itself teaches
    # the fused representation and both detail-injection gates.
    m.aux_loss.backward()
    groups={'head':list(fusion.reconstruction_head.parameters())}
    groups.update({f'FDF{i}':list(block.parameters()) for i,block in enumerate(fusion.fuse)})
    for name in ('wave_fuse_8','wave_fuse_4'):
        block=getattr(fusion.decoder,name)
        for component in ('gate_conv','align_conv','fusion_conv'):
            groups[name+'.'+component]=list(getattr(block,component).parameters())
    for name,params in groups.items():
        grads=[p.grad for p in params if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads),name
        assert sum(g.abs().sum() for g in grads)>0,name


def test_aff_auxiliary_head_never_runs_in_eval_and_old_variant_rejected():
    m=build(recipe('affnet')).eval();calls=[]
    handle=m.fusion.reconstruction_head.register_forward_hook(lambda *args:calls.append(True))
    with torch.inference_mode():
        result=m(torch.randn(1,3,256,256),torch.randn(1,1,256,256))
    handle.remove()
    assert result.shape==(1,7,256,256) and not calls
    assert m.fusion.reconstruction is None and not m.fusion.regularizers
    assert m.fusion.metadata['reconstruction_head_parameters']==sum(p.numel() for p in m.fusion.reconstruction_head.parameters())==3084
    bad=recipe('affnet');bad['fusion_variant']='AUTHOR_FDFV2_SDA_DECODER256_V1'
    with pytest.raises(ValueError):validate_config(bad)

def test_fdmf_enhanced_state_reaches_next_host_stage_and_mi_critics_receive_gradients():
    m=build(recipe('fdmfnet'));a=torch.randn(2,3,256,256);b=torch.randn(2,1,256,256)
    stash={}
    h1=m.fusion.enhance[0][0].register_forward_hook(lambda mod,args,out:stash.__setitem__('enhanced',out[2]))
    h2=m.encoders.opt.stages[1].register_forward_pre_hook(lambda mod,args:stash.__setitem__('next',args[0]))
    logits=m(a,b);h1.remove();h2.remove()
    assert stash['enhanced'] is stash['next']
    assert set(m.fusion.regularizers)=={'club_minimization','mine_maximization'}
    m.loss_from_logits(logits,torch.zeros(2,256,256,dtype=torch.long)).backward()
    missing=['fusion.'+n for n in m.fusion.metadata['source_nondifferentiable_parameters']]
    assert sorted(missing)==sorted(n for n,p in m.named_parameters() if p.requires_grad and p.grad is None)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.fusion.mine.parameters())
    assert m.fusion.fuse[2].LowSelf_x.attn.num_heads==5
    assert m.fusion.fuse[2].LowSelf_x.attn.dim==320

def test_pool1d_formula_counts_boundary_windows_and_eval_dropout_is_zero():
    x=torch.ones(2,3,5)
    with Counter() as counter:y=nn.AvgPool1d(3,1,1,count_include_pad=False)(x);z=nn.Dropout(inplace=True).eval()(y)
    result=counter.result();assert not result['unsupported_count']
    assert sum(row['FLOPs'] for row in result['operator_ledger'])==2*3*(2+3+3+3+2)


def test_logsumexp_formula():
    with Counter() as counter:y=torch.logsumexp(torch.ones(16,1),dim=0)
    result=counter.result();assert not result['unsupported_count']
    assert sum(row['FLOPs'] for row in result['operator_ledger'])==3*16+1
