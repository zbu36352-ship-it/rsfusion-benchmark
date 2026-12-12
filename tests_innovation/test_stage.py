"""Fusion-only source parity, required feedback, FPN64 boundary, and gradients."""
import copy
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.stage import (CMXInnovation,ASAInnovation,PADInnovation,
    ESAInnovation,SAGateInnovation,HOST_WIDTHS)
from rsbench_mechanism.backbone import EncoderPair,state_hash
from rsbench.model import FPNHead
from rsbench_m.interaction import author_classes,module_source
from rsbench_faithful_v2.esanet import esanet_classes

CLASSES=[CMXInnovation,ASAInnovation,PADInnovation,ESAInnovation,SAGateInnovation]

@pytest.fixture(autouse=True)
def cpu_threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def ln(x,module):
    return F.layer_norm(x.permute(0,2,3,1),(x.shape[1],),module.weight,module.bias,1e-6).permute(0,3,1,2).contiguous()


@pytest.mark.parametrize('cls,index,channels',[(CMXInnovation,2,256),(ASAInnovation,1,128)])
def test_cmx_asa_unchanged_source_operator_output_and_input_gradient(cls,index,channels):
    model=cls(6,{'image_size':64}).eval()
    c=model.native_widths[index]
    if cls is CMXInnovation:
        source=module_source('cmx')
        rectify=source.FeatureRectifyModule(c,reduction=1,lambda_c=.5,lambda_s=.5)
        fuse=source.FeatureFusionModule(c,reduction=1,num_heads=model.native_heads[index],norm_layer=nn.BatchNorm2d)
    else:
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.drop import build_dropout
        source=author_classes('asanet/src/layers.py',['SFM','MLP','CFM'],
                               {'ConvModule':ConvModule,'build_dropout':build_dropout})
        rectify=source.SFM(c,reduction=16);fuse=source.CFM(c,reduction=16,drop=0.)
    rectify.load_state_dict(model.rectify[index].state_dict(),strict=True)
    fuse.load_state_dict(model.fuse[index].state_dict(),strict=True)
    rectify.eval();fuse.eval()
    a,b=[torch.randn(2,channels,3,5,requires_grad=True) for _ in range(2)]
    x,y=[v.detach().clone().requires_grad_() for v in (a,b)]
    xx,yy=model.project_opt[index](x),model.project_sar[index](y)
    if cls is CMXInnovation:
        xx,yy=rectify(ln(xx,model.norm_opt[index]),ln(yy,model.norm_sar[index]))
    else:
        xx,yy=rectify(xx,yy);xx,yy=ln(xx,model.norm_opt[index]),ln(yy,model.norm_sar[index])
    expected=(model.feedback_opt[index](xx),model.feedback_sar[index](yy),
              model.readout_project[index](fuse(xx,yy)))
    actual=model.interact(index,a,b)
    for v,w in zip(actual,expected):torch.testing.assert_close(v,w,rtol=0,atol=0)
    ga=torch.autograd.grad(sum(v.square().mean() for v in actual),(a,b))
    gb=torch.autograd.grad(sum(v.square().mean() for v in expected),(x,y))
    for v,w in zip(ga,gb):torch.testing.assert_close(v,w,rtol=1e-5,atol=3e-9)


@pytest.mark.parametrize('shape',[(5,6),(5,7)])
def test_pad_exact_source_scf_fourier_phase_amplitude_and_penalty(shape):
    model=PADInnovation(6,{'image_size':64}).eval()
    source=module_source('pad').PAD_module(64,penalty_weight=.1).eval()
    source.load_state_dict(model.fuse[0].state_dict())
    a,b=[torch.randn(2,64,*shape,requires_grad=True) for _ in range(2)]
    x,y=[v.detach().clone().requires_grad_() for v in (a,b)]
    xx,yy=ln(model.project_opt[0](x),model.norm_opt[0]),ln(model.project_sar[0](y),model.norm_sar[0])
    z=source(xx,yy);penalty=source.penalty_loss
    expected=(model.feedback_opt[0](xx),model.feedback_sar[0](yy),model.readout_project[0](z))
    actual=model.interact(0,a,b)
    for v,w in zip(actual,expected):torch.testing.assert_close(v,w,rtol=0,atol=0)
    torch.testing.assert_close(model.regularizers['amplitude_stage0'],penalty,rtol=0,atol=0)
    ga=torch.autograd.grad(sum(v.square().mean() for v in actual)+model.regularizers['amplitude_stage0'],(a,b))
    gb=torch.autograd.grad(sum(v.square().mean() for v in expected)+penalty,(x,y))
    for v,w in zip(ga,gb):torch.testing.assert_close(v,w,rtol=1e-5,atol=3e-9)


@pytest.mark.parametrize('cls',[ESAInnovation,SAGateInnovation])
def test_esa_sagate_original_crossmodal_algebra_and_parameter_gradient(cls):
    model=cls(6,{'image_size':64}).eval()
    if cls is ESAInnovation:
        utils=esanet_classes('model_utils.py',['SqueezeAndExcitation'])
        original=esanet_classes('rgb_depth_fusion.py',['SqueezeAndExciteFusionAdd'],
                                 {'SqueezeAndExcitation':utils.SqueezeAndExcitation})
        reference=original.SqueezeAndExciteFusionAdd(128).eval();block=model.fusions[2]
        call=lambda m,a,b:(m(a,b),)
    else:
        original=author_classes('sa_gate/model/SA-Gate.nyu/net_util.py',['FilterLayer','FSP','SAGate'])
        reference=original.SAGate(128,128,reduction=16).eval();block=model.gates[1]
        def call(m,a,b):
            (x,y),z=m([a,b]);return x,y,z
    reference.load_state_dict(block.state_dict(),strict=True)
    a,b=[torch.randn(2,128,4,5,requires_grad=True) for _ in range(2)]
    x,y=[v.detach().clone().requires_grad_() for v in (a,b)]
    actual=call(block,a,b);expected=call(reference,x,y)
    for v,w in zip(actual,expected):torch.testing.assert_close(v,w,rtol=0,atol=0)
    ga=torch.autograd.grad(sum(v.square().mean() for v in actual),(a,b,*block.parameters()))
    gb=torch.autograd.grad(sum(v.square().mean() for v in expected),(x,y,*reference.parameters()))
    for v,w in zip(ga,gb):torch.testing.assert_close(v,w,rtol=1e-5,atol=3e-9)


@pytest.mark.parametrize('cls',CLASSES)
def test_standard_pyramid_shared_fpn_only_all_stages_and_fusion_parameters_train(cls):
    hosts=EncoderPair('resnet18',diagnostic=True).train()
    before=state_hash(hosts)
    fusion=cls(6,{'image_size':64}).train()
    assert state_hash(hosts)==before
    # A fusion-only object has no ordinary task classifier, context decoder,
    # author auxiliary logits, or alternative FPN hidden inside it.
    forbidden={'UPerHead','FCNAuxHead','DecoderHead','Head','ASPP','Decoder','DecoderModule',
               'PyramidPoolingModule','NonBottleneck1D','FPNHead'}
    assert not forbidden.intersection(type(m).__name__ for m in fusion.modules())
    assert not any(hasattr(fusion,key) for key in ['head','classifier','decoder','aux_head','auxiliary_head'])
    called={};handles=[]
    for name in ('opt','sar'):
        for i,stage in enumerate(getattr(hosts,name).stages):
            def hook(*_,key=(name,i)):called[key]=called.get(key,0)+1
            handles.append(stage.register_forward_hook(hook))
    features=fusion.forward_features(hosts,torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    assert [tuple(x.shape) for x in features]==[(2,c,s,s) for c,s in zip(HOST_WIDTHS,[16,8,4,2])]
    assert len(called)==8 and all(v==1 for v in called.values())
    head=FPNHead(6,width=64)
    logits=head(features,(64,64))
    loss=F.cross_entropy(logits,torch.randint(0,6,(2,64,64)))+sum(fusion.regularizers.values())
    loss.backward()
    assert loss.isfinite()
    missing=[name for name,p in fusion.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing,missing
    assert all(torch.isfinite(p.grad).all() for p in fusion.parameters() if p.grad is not None)
    for encoder in (hosts.opt,hosts.sar):
        assert encoder.stages[3][-1].conv2.weight.grad is not None
    assert bool(fusion.regularizers)==(cls is PADInnovation)
    for handle in handles:handle.remove()


@pytest.mark.parametrize('cls',[CMXInnovation,ASAInnovation,PADInnovation,SAGateInnovation])
def test_required_feedback_reaches_next_original_encoder_stage(cls):
    fusion=cls(6,{'image_size':64}).eval();hosts=EncoderPair('resnet18',diagnostic=True).eval()
    captured={};expected={};handles=[]
    for name in ('opt','sar'):
        for i in range(1,4):
            def pre(_,args,key=(name,i-1)):captured[key]=args[0].clone()
            handles.append(getattr(hosts,name).stages[i].register_forward_pre_hook(pre))
    if cls is SAGateInnovation:
        for i,gate in enumerate(fusion.gates[:3]):
            def post(_,args,result,i=i):
                expected[('opt',i)],expected[('sar',i)]=[v.clone() for v in result[0]]
            handles.append(gate.register_forward_hook(post))
    else:
        for name in ('opt','sar'):
            for i,layer in enumerate(getattr(fusion,'feedback_'+name)):
                def post(_,args,result,key=(name,i)):expected[key]=result.clone()
                handles.append(layer.register_forward_hook(post))
    with torch.no_grad():fusion.forward_features(hosts,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert set(captured)==set(expected)
    for key in captured:torch.testing.assert_close(captured[key],expected[key],rtol=0,atol=0)
    for h in handles:h.remove()


def test_esa_five_locations_prepool_and_only_optical_fusion_feedback():
    fusion=ESAInnovation(6,{'image_size':64}).eval();hosts=EncoderPair('resnet18',diagnostic=True).eval()
    captures={};merges={};raw_sar={};handles=[]
    for i,block in enumerate(fusion.fusions):
        def post(_,args,result,i=i):merges[i]=result.clone();raw_sar[i]=args[1].clone()
        handles.append(block.register_forward_hook(post))
    for name in ('opt','sar'):
        def pre(_,args,key=(name,0)):captures[key]=args[0].clone()
        handles.append(getattr(hosts,name).stem[3].register_forward_pre_hook(pre))
        for i in range(1,4):
            def pre(_,args,key=(name,i)):captures[key]=args[0].clone()
            handles.append(getattr(hosts,name).stages[i].register_forward_pre_hook(pre))
    with torch.no_grad():features=fusion.forward_features(hosts,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert set(merges)==set(range(5))
    for i in range(4):
        torch.testing.assert_close(captures[('opt',i)],merges[i],rtol=0,atol=0)
        torch.testing.assert_close(captures[('sar',i)],raw_sar[i],rtol=0,atol=0)
    for h in handles:h.remove()


@pytest.mark.parametrize('cls',CLASSES)
def test_invalid_options_size_and_singleton_training_rejected_before_mutation(cls):
    for opts in [{'image_size':64,'feedback':False},{'image_size':64.5},{'image_size':True}]:
        with pytest.raises(ValueError):cls(6,opts)
    fusion=cls(6,{'image_size':64}).train();hosts=EncoderPair('resnet18',diagnostic=True).train()
    before=state_hash(hosts)
    with pytest.raises(ValueError,match='batch>=2'):
        fusion.forward_features(hosts,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert state_hash(hosts)==before


