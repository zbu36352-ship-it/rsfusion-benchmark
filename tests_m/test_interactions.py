"""CPU-only source parity, graph invariants and fail-closed admission checks."""
import importlib.util
import torch
import pytest
from rsbench_m.interaction import (AuthorStage, build, checked_source, SOURCES)

torch.set_num_threads(2)

def direct_module(key):
    path = checked_source(key)
    spec = importlib.util.spec_from_file_location('independent_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('method,channels,heads', [
    ('cmx',64,1),('cmx',128,2),('cmx',320,5),('cmx',512,8),
    ('sa_gate',64,None),('sa_gate',256,None),('pad',64,None),('pad',128,None)])
def test_pinned_stage_numerical_and_input_gradient_parity(method,channels,heads):
    torch.manual_seed(731)
    adapter = AuthorStage(method, channels, heads).eval()
    if method=='cmx':
        source=direct_module('cmx/models/net_utils.py')
        rectify=source.FeatureRectifyModule(channels, reduction=1).eval()
        fuse=source.FeatureFusionModule(channels, reduction=1,num_heads=heads).eval()
        rectify.load_state_dict(adapter.rectify.state_dict())
        fuse.load_state_dict(adapter.fuse.state_dict())
        def reference(a,b):
            aa,bb=rectify(a,b)
            return aa,bb,fuse(aa,bb)
    elif method=='sa_gate':
        source=direct_module('sa_gate/model/SA-Gate.nyu/net_util.py')
        fuse=source.SAGate(channels,channels,reduction=16).eval()
        fuse.load_state_dict(adapter.fuse.state_dict())
        def reference(a,b):
            (aa,bb),z=fuse([a,b]);return aa,bb,z
    else:
        source=direct_module('pad/src/PAD_module.py')
        fuse=source.PAD_module(channels).eval()
        fuse.load_state_dict(adapter.fuse.state_dict())
        def reference(a,b):return a,b,fuse(a,b)
    a=torch.randn(2,channels,7,8,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    ar,br=a.detach().clone().requires_grad_(),b.detach().clone().requires_grad_()
    actual=adapter(a,b);expected=reference(ar,br)
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
    sum(x.square().mean() for x in actual).backward()
    sum(x.square().mean() for x in expected).backward()
    torch.testing.assert_close(a.grad,ar.grad,rtol=0,atol=0)
    torch.testing.assert_close(b.grad,br.grad,rtol=0,atol=0)
    if method=='pad':torch.testing.assert_close(adapter.aux_loss,fuse.penalty_loss,rtol=0,atol=0)


def test_cmx_native_uses_concrete_mit_heads_norm_feedback_and_readouts():
    model=build('cmx',dict(classes=6,pretrained=False)).eval()
    assert model.protocol['channels']==[64,128,320,512]
    assert model.protocol['heads']==[1,2,5,8]
    assert model.head.linear_c3.proj.in_features==320
    assert model.head.linear_c1.proj.out_features==512
    assert model.head.linear_fuse[1].eps==1e-3
    recorded={}
    def corrected_hook(_module,_inputs,output):recorded['corrected']=output
    def next_hook(_module,inputs):recorded['consumed']=inputs[0]
    h=model.backbone.FRMs[0].register_forward_hook(corrected_hook)
    h2=model.backbone.patch_embed2.register_forward_pre_hook(next_hook)
    with torch.no_grad():y=model(torch.randn(1,3,64,64),torch.randn(1,3,64,64))
    assert y.shape==(1,6,64,64)
    assert recorded['corrected'][0] is recorded['consumed']
    h.remove();h2.remove()


def test_sa_native_readout_dilation_and_auxiliary_loss():
    model=build('sa_gate',dict(classes=6,pretrained=False)).eval()
    assert len(model.native.backbone.layer3)==23
    assert model.native.backbone.sagates[2].fsp_rgb.filter.fc[0].in_features==2048
    assert model.native.backbone.layer4[0].conv2.stride==(1,1)
    assert model.auxiliary_weight==.2
    a,b=torch.randn(1,3,64,64),torch.randn(1,3,64,64)
    label=torch.randint(0,6,(1,64,64))
    with torch.no_grad():
        pred=model(a,b)
        expected=torch.nn.functional.cross_entropy(pred,label)+.2*torch.nn.functional.cross_entropy(model.auxiliary_logits,label)
        torch.testing.assert_close(model.loss(a,b,label),expected)


@pytest.mark.parametrize('method',['asanet','pad'])
def test_missing_native_dependency_does_not_fallback(method):
    with pytest.raises(RuntimeError,match='BLOCKED'):build(method,dict(classes=6,pretrained=False))


def test_cmx_incompatible_heads_and_undeclared_sar_mapping_rejected():
    with pytest.raises(ValueError,match='head count'):AuthorStage('cmx',256,5)
    m=build('cmx',dict(classes=6,pretrained=False,backbone='mit_b0')).eval()
    with pytest.raises(ValueError,match='declare sar_adapter'):
        m(torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    with pytest.raises(ValueError,match='checkpoint'):
        build('cmx',dict(classes=6))


def test_pad_feedback_is_not_silently_invented():
    with pytest.raises(ValueError,match='no encoder feedback'):
        build('pad',dict(classes=6,pretrained=False,variant='controlled_r18',feedback=True))
