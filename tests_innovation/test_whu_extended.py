"""Source algebra, real-batch configuration, auxiliary supervision and tiling."""
import copy
from pathlib import Path
import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.extended import ChunkedMCAM,mca_source,whf_source,ref_source
from rsbench_innovation.model import METHODS,BASELINES,build,validate_config
from rsbench_innovation.runtime import predict_evaluation
from rsbench_innovation.protocol import comparison_signature

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'configs/innovation/resnet18/whu/full'
torch.set_num_threads(2)

def cfg(method):return yaml.safe_load((CFG/f'{method}_seed100.yaml').read_text())

def test_whu_recipes_actual16_and_all_registered_methods():
    files=list(CFG.glob('*.yaml'));assert len(files)==len(METHODS)+len(BASELINES)
    assert {yaml.safe_load(p.read_text())['seed'] for p in files}=={100}
    observed=set();signatures={}
    for p in files:
        c=yaml.safe_load(p.read_text());validate_config(c);observed.add(c['method'])
        assert (c['microbatch'],c['accumulation_steps'],c['effective_batch_size'])==(16,1,16)
        assert c['classes']==7 and c['label_map'][0]==c['label_map'][255]==255
        assert c['eval_mode']=='tiled_nonoverlap' and c['eval_tile_size']==256
        signatures.setdefault(c['init_seed'],set()).add(comparison_signature(c))
    assert observed==set(METHODS)|set(BASELINES)
    assert all(len(v)==1 for v in signatures.values())
    c=cfg('refnet_r18_fpn64');c.update(microbatch=2,accumulation_steps=8)
    with pytest.raises(ValueError,match='actual16'):validate_config(c)

def test_mcam_query_chunking_matches_unofficial_source_values_and_gradients():
    torch.manual_seed(99)
    m=ChunkedMCAM(8,chunk=3).train()
    with torch.no_grad():m.native.W.weight.normal_(std=.1)
    reference=copy.deepcopy(m.native)
    x,y=[torch.randn(2,8,3,5,requires_grad=True) for _ in range(2)]
    u,v=[z.detach().clone().requires_grad_() for z in (x,y)]
    actual=m(x,y);expected=reference(u,v)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-7)
    got=torch.autograd.grad(actual.square().sum(),(x,y,*m.parameters()))
    want=torch.autograd.grad(expected.square().sum(),(u,v,*reference.parameters()))
    for a,b in zip(got,want):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-7)

def test_whf_native_sffm_and_haar_frequency_contract():
    src=whf_source();m=src.SpatialFrequencyFusionModule(8,8).eval()
    a,b=[torch.randn(2,8,5,7,requires_grad=True) for _ in range(2)]
    x,y=m.proj_in(a),m.proj_freq(b)
    expected=m.conv(torch.cat([x+m.sa(x-y)*y,y],1))+a
    torch.testing.assert_close(m(a,b),expected,rtol=0,atol=0)
    x=torch.ones(2,1,8,10);low,high=src.wave(x)
    assert low.shape==high.shape==x.shape and high.count_nonzero()==0
    checker=(torch.arange(8)[:,None]+torch.arange(10)[None,:]).remainder(2).float()[None,None]
    _,high=src.wave(checker)
    assert set(high.unique().tolist())=={0.,255.}

class PixelModel(nn.Module):
    def forward(self,a,b):return torch.cat([a[:,:1],b],1)

def test_tile_stitch_preserves_every_pixel_and_rejects_incomplete_coverage():
    a=torch.arange(2*3*12*16).float().reshape(2,3,12,16);b=-a[:,:1]
    c={'eval_mode':'tiled_nonoverlap','eval_tile_size':4,'classes':2}
    result=predict_evaluation(c,PixelModel(),a,b)
    torch.testing.assert_close(result,torch.cat([a[:,:1],b],1),rtol=0,atol=0)
    with pytest.raises(ValueError,match='multiples'):predict_evaluation(c,PixelModel(),a[...,:11,:],b[...,:11,:])

@pytest.mark.parametrize('method,weight',[('refnet_r18_fpn64',.005),('whfnet_r18_fpn64',.3)])
def test_auxiliary_ce_uses_valid_pixel_denominator_and_source_weight(method,weight):
    from rsbench_innovation.model import InnovationModel
    m=object.__new__(InnovationModel);nn.Module.__init__(m)
    m.method=method;m.config={'classes':3};m.aux_loss=torch.tensor(0.)
    y=torch.randn(2,3,3,4,requires_grad=True);t=torch.randint(0,3,(2,3,4));t[0,0]=255
    m._aux_logits={k:torch.randn_like(y,requires_grad=True) for k in ('opt','sar')}
    parts=m.loss_components(y,t);value,count,w=parts['specific']
    expected=sum(F.cross_entropy(z,t,ignore_index=255,reduction='sum') for z in m._aux_logits.values())
    torch.testing.assert_close(value,expected);assert count==int((t!=255).sum()) and w==weight
    t.fill_(255);parts=m.loss_components(y,t)
    assert parts['main'][0].item()==parts['specific'][0].item()==0

@pytest.mark.skipif(not torch.cuda.is_available(),reason='native scan requires CUDA')
def test_ref_core_kernel_matches_independent_state_recurrence_and_gradients():
    torch.manual_seed(3);src=ref_source();b,d,n,l,k=2,8,1,9,4
    tensors=[torch.randn(b,d,l,device='cuda')*.1,torch.randn(b,d,l,device='cuda')*.1,
      -torch.rand(d,n,device='cuda'),torch.randn(b,k,n,l,device='cuda')*.1,
      torch.randn(b,k,n,l,device='cuda')*.1,torch.randn(d,device='cuda')*.1,torch.randn(d,device='cuda')*.1]
    left=[x.requires_grad_() for x in tensors];right=[x.detach().clone().requires_grad_() for x in left]
    actual=src.SelectiveScanCore.apply(*left,True,1,1,True)
    u,delta,A,B,C,D,bias=right;delta=F.softplus(delta+bias[None,:,None])
    B=B.repeat_interleave(d//k,dim=1);C=C.repeat_interleave(d//k,dim=1)
    state=torch.zeros(b,d,n,device='cuda');ys=[]
    for i in range(l):
        state=torch.exp(delta[:,:,i,None]*A)*state+delta[:,:,i,None]*B[:,:,:,i]*u[:,:,i,None]
        ys.append((state*C[:,:,:,i]).sum(-1)+D*u[:,:,i])
    expected=torch.stack(ys,-1)
    torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-6)
    got=torch.autograd.grad(actual.square().sum(),left);want=torch.autograd.grad(expected.square().sum(),right)
    for x,y in zip(got,want):torch.testing.assert_close(x,y,rtol=5e-4,atol=3e-6)


@pytest.mark.parametrize('method',['refnet_r18_fpn64','mcanet_r18_fpn64','whfnet_r18_fpn64'])
def test_new_models_common_head_training_auxiliaries_and_inference(method):
    if method=='refnet_r18_fpn64' and not torch.cuda.is_available():pytest.skip('native CUDA scan')
    c=cfg(method);c.update(purpose='graph_check',backbone_checkpoint=None,train_crop=64,mechanism={'image_size':64},eval_tile_size=64)
    c.pop('experiment_cohort')
    device='cuda' if method=='refnet_r18_fpn64' else 'cpu'
    model=build(c).to(device).train()
    a=torch.randn(2,3,64,64,device=device);b=torch.randn(2,1,64,64,device=device)
    t=torch.randint(0,7,(2,64,64),device=device);t[0,0]=255
    calls=[];hook=model.head.register_forward_hook(lambda *args:calls.append(1))
    y=model(a,b);loss=model.loss_from_logits(y,t);loss.backward()
    assert y.shape==(2,7,64,64) and torch.isfinite(loss)
    assert len(calls)==(1 if method=='mcanet_r18_fpn64' else 3)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    calls.clear();model.eval();specific=[];hs=[]
    if method=='refnet_r18_fpn64':
        hs=[layer.register_forward_hook(lambda *args:specific.append(1)) for layer in model.fusion.opt_specific]
    with torch.inference_mode():z=model(a,b)
    assert z.shape==y.shape and len(calls)==1 and model.fusion.training_auxiliaries=={}
    assert not specific
    for h in [hook,*hs]:h.remove()
