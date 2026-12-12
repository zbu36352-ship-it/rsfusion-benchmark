import copy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import yaml
from rsbench_innovation.sigma import source,SigmaInnovation,VARIANT,checked,declarations
from rsbench_innovation.sigma_scan import cpu_scan
from rsbench_innovation.model import build,validate_config
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def independent_reference(u,delta,A,B,C,D,bias,softplus=True):
    if B.ndim==3:B=B[:,None]
    if C.ndim==3:C=C[:,None]
    batch,channels,length=u.shape;groups=B.shape[1];n=A.shape[-1]
    dt=torch.nn.functional.softplus(delta+bias[None,:,None]) if softplus else delta+bias[None,:,None]
    state=u.new_zeros(batch,channels,n);outputs=[]
    ids=torch.arange(channels,device=u.device)//(channels//groups)
    for t in range(length):
        state=torch.exp(dt[:,:,t,None]*A[None])*state+dt[:,:,t,None]*B[:,ids,:,t]*u[:,:,t,None]
        outputs.append((state*C[:,ids,:,t]).sum(-1)+D[None]*u[:,:,t])
    return torch.stack(outputs,-1)


@pytest.mark.parametrize('groups',[1,2])
@pytest.mark.parametrize('softplus',[False,True])
def test_cpu_chunk_state_carry_and_all_gradients_match_independent_recurrence(groups,softplus):
    torch.manual_seed(100);dtype=torch.double
    args=[torch.randn(2,4,131,dtype=dtype),torch.rand(2,4,131,dtype=dtype),-torch.rand(4,3,dtype=dtype),torch.randn(2,groups,3,131,dtype=dtype),torch.randn(2,groups,3,131,dtype=dtype),torch.randn(4,dtype=dtype),torch.rand(4,dtype=dtype)]
    args=[x.requires_grad_() for x in args]
    a=cpu_scan(*args,softplus);b=independent_reference(*args,softplus);torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
    weight=torch.randn_like(a);ga=torch.autograd.grad((a*weight).sum(),args,retain_graph=True);gb=torch.autograd.grad((b*weight).sum(),args)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-9)


def test_cromb_exchanges_c_only_and_keeps_modality_own_state_dynamics():
    s=source();m=s.Cross_Mamba_Attention_SSM(d_model=8,d_state=4);x=torch.randn(2,11,16);y=torch.randn_like(x);calls=[];orig=s.backend.scan
    def spy(*args,**kwargs):calls.append(args);return orig(*args,**kwargs)
    s.backend.scan=spy;m(x,y)
    own_x=m.x_proj_1(x.reshape(-1,16));own_y=m.x_proj_2(y.reshape(-1,16))
    bx,cx=own_x[:,-8:-4].view(2,11,4).transpose(1,2),own_x[:,-4:].view(2,11,4).transpose(1,2)
    by,cy=own_y[:,-8:-4].view(2,11,4).transpose(1,2),own_y[:,-4:].view(2,11,4).transpose(1,2)
    assert len(calls)==2
    torch.testing.assert_close(calls[0][0],x.transpose(1,2));torch.testing.assert_close(calls[1][0],y.transpose(1,2))
    torch.testing.assert_close(calls[0][3],bx);torch.testing.assert_close(calls[0][4],cy)
    torch.testing.assert_close(calls[1][3],by);torch.testing.assert_close(calls[1][4],cx)
    torch.testing.assert_close(calls[0][2],-m.A_log_1.exp());torch.testing.assert_close(calls[1][2],-m.A_log_2.exp())


def test_conmb_scans_full_concatenated_modalities_in_both_directions():
    s=source();m=s.ConMB_SS2D(d_model=16,d_state=4);x=torch.randn(2,3,5,16);y=torch.randn_like(x);calls=[];original=s.backend.scan
    def spy(*args,**kwargs):calls.append(args);return original(*args,**kwargs)
    s.backend.scan=spy;m(x,y)
    xp=m.act(m.conv2d(m.in_proj(x).permute(0,3,1,2)));yp=m.act(m.conv2d_modalx(m.in_proj_modalx(y).permute(0,3,1,2)))
    seq=torch.cat([xp.flatten(2),yp.flatten(2)],-1)
    expected=torch.stack([seq,seq.flip(-1)],1).flatten(1,2)
    assert len(calls)==1 and calls[0][0].shape[-1]==30
    torch.testing.assert_close(calls[0][0],expected)


def test_sigma_preserves_complete_native_feature_decoder_before_common_fpn():
    c=yaml.safe_load((ROOT/'configs/innovation/resnet18/whu/full/sigma_r18_fpn64_seed100.yaml').read_text());c.update(purpose='graph_check',backbone_checkpoint=None,train_crop=64,eval_tile_size=64,experiment_cohort='DIAGNOSTIC_ONLY');c['mechanism']={'image_size':64}
    m=build(c);m.eval();seen=[];fused=[];public=[]
    for block in m.fusion.concat:block.register_forward_hook(lambda mod,args,out:fused.append(out))
    for group in m.fusion.decoder:
        for block in group.blocks:block.register_forward_hook(lambda *args:seen.append(True))
    m.fusion.register_forward_hook(lambda *args:None) # forward_features called directly; explicit capture below
    with torch.inference_mode():out=m.fusion.forward_features(m.encoders,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert len(seen)==12 and [list(t.shape[1:]) for t in out]==[[64,16,16],[128,8,8],[256,4,4],[512,2,2]]
    s=source();env=vars(s).copy();declarations('models/decoders/MambaDecoder.py',{'FinalUpsample_X4','MambaDecoder'},env)
    native=env['MambaDecoder'](img_size=[64,64],in_channels=[64,128,256,512],num_classes=7,embed_dim=64)
    native.layers_up[0].load_state_dict(m.fusion.expand.state_dict())
    for a,b in zip(native.layers_up[1:],m.fusion.decoder):a.load_state_dict(b.state_dict())
    native.norm_up.load_state_dict(m.fusion.norm.state_dict());native.eval()
    with torch.inference_mode():expected=native.forward_up_features([x.permute(0,3,1,2).contiguous() for x in fused])
    torch.testing.assert_close(out[0],expected.permute(0,3,1,2),atol=1e-6,rtol=1e-5)
    assert len(checked()['commit'])==40


@pytest.mark.parametrize('dataset',['whu','potsdam'])
def test_sigma_recipes_keep_every_common_condition(dataset):
    folder=ROOT/f'configs/innovation/resnet18/{dataset}/full';base=yaml.safe_load((folder/'concat_r18_fpn64_seed100.yaml').read_text());c=yaml.safe_load((folder/'sigma_r18_fpn64_seed100.yaml').read_text());validate_config(c)
    for k,v in base.items():
        if k not in {'method','recipe_status','adaptation_status'}:assert c[k]==v,k
    assert c['microbatch']==16 and c['accumulation_steps']==1 and c['seed']==c['init_seed']==100
    bad=copy.deepcopy(c);bad.pop('fusion_variant')
    with pytest.raises(ValueError):validate_config(bad)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA verification waits for existing formal training')
def test_cuda_core_scan_matches_reference_forward_and_all_gradients():
    s=source();torch.manual_seed(100)
    for groups in (1,2,4):
        args=[torch.randn(2,8,133,device='cuda'),torch.rand(2,8,133,device='cuda'),-torch.rand(8,4,device='cuda'),torch.randn(2,groups,4,133,device='cuda'),torch.randn(2,groups,4,133,device='cuda'),torch.randn(8,device='cuda'),torch.rand(8,device='cuda')]
        if groups==1:args[3]=args[3].squeeze(1);args[4]=args[4].squeeze(1)
        args=[x.requires_grad_() for x in args]
        a=s.backend.scan(*args,True,1);b=independent_reference(*args,True)
        torch.testing.assert_close(a,b,rtol=5e-4,atol=5e-4)
        weight=torch.randn_like(a);ga=torch.autograd.grad((a*weight).sum(),args,retain_graph=True);gb=torch.autograd.grad((b*weight).sum(),args)
        for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=2e-3,atol=2e-3)


def test_concat_alias_is_memory_only_and_matches_cat_cost():
    from rsbench_innovation.flops_ops import Counter
    a=torch.randn(2,3);b=torch.randn(2,3)
    counter=Counter()
    with counter:y=torch.concat([a,b],dim=1)
    torch.testing.assert_close(y,torch.cat([a,b],dim=1))
    report=counter.result();assert report['unsupported_count']==0
    assert sum(report['classified_partial_FLOPs'].values())==0
