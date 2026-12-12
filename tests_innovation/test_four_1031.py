import copy
from pathlib import Path
import pytest
import torch
import yaml
import torchvision
from torch import nn
from torch.nn import functional as F
from types import MethodType
from rsbench_innovation.four_1031 import declarations,ChunkedPAM,PaperTriplet,chunked_cross_class,MRFSInnovation,VARIANTS,checked
from rsbench_innovation.model import build,validate_config
from rsbench_innovation.flops_ops import Counter,coordinate_work
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def compare_gradients(left,right,a,b):
    right.load_state_dict(left.state_dict());left.double();right.double();left.eval();right.eval()
    x=a.double().requires_grad_();y=b.double().requires_grad_() if b is not None else None
    actual=left(x,y,19,17) if y is not None else left(x)
    expected=right(x,y,19,17) if y is not None else right(x)
    if not isinstance(actual,tuple):actual=(actual,);expected=(expected,)
    for u,v in zip(actual,expected):torch.testing.assert_close(u,v,rtol=1e-9,atol=1e-9)
    weights=[torch.randn_like(t) for t in actual]
    gl=torch.autograd.grad(sum((t*w).sum() for t,w in zip(actual,weights)),(x,*((y,) if y is not None else ()),*left.parameters()),retain_graph=True)
    gr=torch.autograd.grad(sum((t*w).sum() for t,w in zip(expected,weights)),(x,*((y,) if y is not None else ()),*right.parameters()))
    for u,v in zip(gl,gr):torch.testing.assert_close(u,v,rtol=1e-8,atol=1e-8)


def test_exact_chunked_pam_preserves_public_attention_and_gradients():
    src=declarations('taffn','TAFFN/attention.py',{'PAM_Module','CAM_Module'})
    native=src.PAM_Module(32);native.gamma.data.fill_(.7)
    # Keep identical state-dict prefix by wrapping both native and chunked blocks.
    class Native(nn.Module):
        def __init__(self,m):super().__init__();self.source=m
        def forward(self,x):return self.source(x)
    compare_gradients(ChunkedPAM(copy.deepcopy(native)),Native(native),torch.randn(2,32,19,17),None)


@pytest.mark.parametrize('batch',[1,2])
@pytest.mark.parametrize('training',[False,True])
def test_paper_triplet_chunked_forward_and_all_gradients_match_dense_formula(batch,training):
    torch.manual_seed(123)
    m=PaperTriplet(8,channels=4,query_chunk=4).double().train(training)
    with torch.no_grad():m.alpha.fill_(.3);m.beta.fill_(.4);m.gamma.fill_(.5)
    a=torch.randn(batch,8,3,5,dtype=torch.double,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    def conv(x,layer):
        return F.conv2d(x,layer.weight,layer.bias,stride=layer.stride,
                        padding=layer.padding,dilation=layer.dilation)
    fo,fs=conv(a,m.opt),conv(b,m.aux)
    q=conv(fs,m.pam.query_conv).flatten(2).float().transpose(1,2)
    k=conv(fs,m.pam.key_conv).flatten(2).float()
    attention=(q@k).softmax(-1)
    optical,sar=fo.flatten(2).float(),fs.flatten(2).float()
    es=m.alpha*(sar@attention.transpose(1,2))
    eo=m.beta*((optical@optical.transpose(1,2)).softmax(-1)@optical)
    ec=m.gamma*(optical@attention.transpose(1,2))
    es,eo,ec=(x.reshape_as(fo).to(fo.dtype) for x in (es,eo,ec))
    expected=conv(torch.cat((es+eo,ec),1),m.output)
    actual=m(a,b)
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
    target=torch.randn_like(actual);args=(a,b,*m.parameters())
    ga=torch.autograd.grad((actual*target).sum(),args,retain_graph=True)
    gb=torch.autograd.grad((expected*target).sum(),args)
    for u,v in zip(ga,gb):
        assert torch.isfinite(u).all()
        torch.testing.assert_close(u,v,rtol=3e-5,atol=3e-5)


def test_paper_triplet_zero_scalars_and_nonlocal_optical_values():
    m=PaperTriplet(4,channels=4,query_chunk=4)
    assert all(p.item()==0 for p in (m.alpha,m.beta,m.gamma))
    with torch.no_grad():
        m.pam.query_conv.weight.zero_();m.pam.query_conv.bias.zero_()
        m.pam.key_conv.weight.zero_();m.pam.key_conv.bias.zero_()
        m.gamma.fill_(1)
    optical=torch.zeros(1,4,3,5);optical[:,:,0,0]=1
    sar=torch.zeros_like(optical)
    es,eo,ec=m.attention_features(optical,sar)
    torch.testing.assert_close(ec,torch.full_like(ec,1/15))
    assert not es.any() and not eo.any()
    # Optical values must reach other pixels even where the SAR feature is zero.
    assert ec[:,:,2,4].min()>0


def test_taffn_rejects_retired_product_variant():
    cfg=yaml.safe_load((ROOT/'configs/innovation/resnet18/whu/full/taffn_r18_fpn64_seed100.yaml').read_text())
    assert cfg['fusion_variant']=='PAPER_TRIPLET32_SAR_SPATIAL_OPTICAL_V2'
    cfg['fusion_variant']='PUBLIC_TRIPLET32_DENSE4_V1'
    with pytest.raises(ValueError):validate_config(cfg)


@pytest.mark.parametrize('sr',[1,2])
def test_exact_chunked_cfformer_attention_preserves_all_values_and_gradients(sr):
    src=declarations('cfformer','models/new_model/modules.py',{'CrossAttention'})
    native=src.CrossAttention(32,num_heads=4,sr_ratio=sr)
    adapt=copy.deepcopy(native);adapt.forward=MethodType(chunked_cross_class(src.CrossAttention).forward,adapt)
    compare_gradients(adapt,native,torch.randn(2,323,32),torch.randn(2,323,32))


@pytest.mark.parametrize('dataset',['whu','potsdam'])
def test_four_recipes_follow_common_data_model_training_metrics(dataset):
    d=ROOT/f'configs/innovation/resnet18/{dataset}/full';base=yaml.safe_load((d/'concat_r18_fpn64_seed100.yaml').read_text())
    for name in VARIANTS:
        c=yaml.safe_load((d/f'{name}_r18_fpn64_seed100.yaml').read_text());validate_config(c)
        for k,v in base.items():
            if k not in {'method','recipe_status','adaptation_status','mechanism'}:assert c[k]==v,(name,k)
        assert c['mechanism']['image_size']==base['mechanism']['image_size']
        if name=='mrfs':assert c['mechanism']['input_normalization']==c['normalization']
        assert c['microbatch']==16 and c['accumulation_steps']==1 and c['seed']==c['init_seed']==100
        bad=copy.deepcopy(c);bad.pop('fusion_variant')
        with pytest.raises(ValueError):validate_config(bad)
        assert len(checked(name)['commit'])==40


def test_mrfs_image_objective_equals_released_mfnet_recipe_and_gradients():
    c=yaml.safe_load((ROOT/'configs/innovation/resnet18/whu/full/mrfs_r18_fpn64_seed100.yaml').read_text())
    m=MRFSInnovation(7,c['mechanism']);a=torch.rand(2,3,9,11);b=torch.rand(2,1,9,11).repeat(1,3,1,1)
    m.image=torch.rand_like(a,requires_grad=True);m.raw_inputs=(a,b)
    # Only remove hardcoded CUDA placement; all author objective mathematics untouched.
    path=ROOT/'third_party_innovation/four_1031/mrfs/MFNet/utils/loss_utils.py'
    env={};exec(path.read_text().replace('.cuda()',''),env)
    expected=.1*env['FusionLoss']()([a,b],m.image,torch.ones_like(a))
    actual=m.image_loss(torch.zeros(2,9,11,dtype=torch.long))
    torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)
    ga=torch.autograd.grad(actual,m.image,retain_graph=True)[0];gb=torch.autograd.grad(expected,m.image)[0]
    torch.testing.assert_close(ga,gb,atol=1e-7,rtol=1e-6)


@pytest.mark.parametrize('name',['mrfs','cfformer'])
def test_corrected_dual_states_really_feed_the_next_host_stage(name):
    c=yaml.safe_load((ROOT/f'configs/innovation/resnet18/whu/full/{name}_r18_fpn64_seed100.yaml').read_text());m=build(c);m.eval();seen={}
    m.fusion.correct[0].register_forward_hook(lambda mod,args,out:seen.update(corrected=out))
    m.encoders.opt.stages[1].register_forward_pre_hook(lambda mod,args:seen.update(next_opt=args[0]))
    m.encoders.sar.stages[1].register_forward_pre_hook(lambda mod,args:seen.update(next_aux=args[0]))
    with torch.inference_mode():m(torch.randn(1,3,256,256),torch.randn(1,1,256,256))
    assert seen['next_opt'] is seen['corrected'][0] and seen['next_aux'] is seen['corrected'][1]


def test_miefnet_keeps_graph6_relation_and_three_recursive_decoder_states():
    c=yaml.safe_load((ROOT/'configs/innovation/resnet18/whu/full/miefnet_r18_fpn64_seed100.yaml').read_text());m=build(c);seen=[]
    for block in m.fusion.graph:block.register_forward_hook(lambda *args:seen.append('graph'))
    m.fusion.relation.register_forward_hook(lambda *args:seen.append('relation'))
    for block in m.fusion.fuse:block.register_forward_hook(lambda *args:seen.append('decode'))
    y=m(torch.randn(2,3,256,256),torch.randn(2,1,256,256));y.mean().backward()
    assert seen==['graph']*6+['relation']+['decode']*3
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert y.shape==(2,7,256,256) and len(m.fusion.encoder.blocks)==1
    bad=copy.deepcopy(c);bad.update(train_crop=64,mechanism={'image_size':64})
    with pytest.raises(ValueError):validate_config(bad)


def test_added_cost_rules_are_explicit_and_nonzero():
    x=torch.randn(2,3,5,7)
    counter=Counter()
    with counter:F.interpolate(x,size=(9,11),mode='bicubic',align_corners=False)
    result=counter.result();assert result['unsupported_count']==0
    expected=35*2*3*9*11+48*2*9*11+coordinate_work(9,11,False)
    assert sum(result['classified_partial_FLOPs'].values())==expected
    counter=Counter()
    with counter:F.l1_loss(x,torch.zeros_like(x))
    assert counter.result()['unsupported_count']==0
    assert sum(counter.result()['classified_partial_FLOPs'].values())==3*x.numel()


def test_cfformer_uses_actual_author_resnet_constructor_positions():
    from rsbench_innovation.four_1031 import CFFormerInnovation
    m=CFFormerInnovation(7,{'image_size':256})
    assert [x.cross.cross_attn.sr_ratio for x in m.fuse]==[8,4,2,1]
    assert [x.cross.cross_attn.num_heads for x in m.fuse]==[1,2,4,8]
    assert [x.cross.cross_attn.dim for x in m.fuse]==[64,128,256,256]
