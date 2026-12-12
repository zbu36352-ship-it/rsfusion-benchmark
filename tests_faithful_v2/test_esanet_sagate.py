"""Complete source mechanisms, propagation and native readout verification."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_faithful_v2.esanet import ESAFaithful,esanet_source,checked_esanet_source,VENDOR
from rsbench_faithful_v2.sagate import SAGateFaithful,sagate_source
from rsbench_mechanism.backbone import EncoderPair,state_hash
from rsbench.nine_author_modules import esanet_se


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


def test_esanet_source_pinning_and_exact_se_gradient():
    manifest=json.loads((VENDOR/'source_manifest.json').read_text())
    assert manifest['commit']=='820c5bb633e49e69dcd075d4330165bb540a0cc9'
    for name in manifest['files']:
        assert hashlib.sha256((VENDOR/name).read_bytes()).hexdigest()==manifest['files'][name]['sha256']
        assert checked_esanet_source(name)
    adapter=ESAFaithful(3,{'image_size':64}).eval()
    new=adapter.fusions[0]
    # Independently pinned, already existing author SE loader is the oracle;
    # these two snapshots must preserve precisely the same feature operation.
    oracle=esanet_se(64).eval();oracle.load_state_dict(new.state_dict(),strict=True)
    x=torch.randn(2,64,4,4,requires_grad=True);y=torch.randn_like(x,requires_grad=True)
    xr=x.detach().clone().requires_grad_();yr=y.detach().clone().requires_grad_()
    actual=new(x,y);expected=oracle(xr,yr)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    ga=torch.autograd.grad(actual.square().sum(),(x,y))
    ge=torch.autograd.grad(expected.square().sum(),(xr,yr))
    for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=0,atol=0)


def _snapshot_inputs(container,key):
    def hook(module,args):container[key]=args[0].detach().clone()
    return hook


def _snapshot_outputs(container,key):
    def hook(module,args,value):container[key]=value.detach().clone()
    return hook


def _all_finite_grads(module,exclude=()):
    missing=[n for n,p in module.named_parameters() if p.requires_grad and p.grad is None and n not in exclude]
    assert not missing,missing
    grads=[p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads)>0


def test_esanet_five_feedback_three_skips_native_decoder_and_side_gradients():
    model=ESAFaithful(3,{'image_size':64}).train()
    host=EncoderPair('resnet18',seed=13,diagnostic=True).eval()
    # Native decoder operators preserve the selected recipe, not constructor
    # defaults (which would use 1 block,128 channels and ordinary bilinear).
    assert len(model.fusions)==5
    blocks=[model.decoder.decoder_module_1,model.decoder.decoder_module_2,model.decoder.decoder_module_3]
    assert [len(b.decoder_blocks) for b in blocks]==[3,3,3]
    assert [b.conv3x3[0].out_channels for b in blocks]==[512,256,128]
    assert [f[0].output_size for f in model.context_module.features]==[1,5]
    expected=torch.tensor([[.0625,.125,.0625],[.125,.25,.125],[.0625,.125,.0625]])
    ups=[b.upsample for b in blocks]+[model.decoder.upsample1,model.decoder.upsample2]
    for up in ups:
        assert up.mode=='nearest'
        assert up.conv.groups==up.conv.in_channels==up.conv.out_channels
        assert isinstance(up.pad,nn.Identity) and up.conv.padding==(1,1)
        torch.testing.assert_close(up.conv.weight[:,0],expected.expand(up.conv.out_channels,-1,-1),rtol=0,atol=0)
        assert torch.equal(up.conv.bias,torch.zeros_like(up.conv.bias))
    outputs={};inputs={};hooks=[];side_shapes=[]
    for i,fusion in enumerate(model.fusions):hooks.append(fusion.register_forward_hook(_snapshot_outputs(outputs,('fusion',i))))
    for label,encoder in [('opt',host.opt),('sar',host.sar)]:
        hooks.append(encoder.stem[3].register_forward_pre_hook(_snapshot_inputs(inputs,(label,'pool'))))
        for i,stage in enumerate(encoder.stages):
            hooks.append(stage.register_forward_pre_hook(_snapshot_inputs(inputs,(label,i))))
            hooks.append(stage.register_forward_hook(_snapshot_outputs(outputs,(label,i))))
    for i,project in enumerate(model.skip_project):hooks.append(project.register_forward_pre_hook(_snapshot_inputs(inputs,('skip',i))))
    try:
        result=model(host,torch.randn(2,3,64,64),torch.randn(2,1,64,64))
        assert result.shape==(2,3,64,64)
        torch.testing.assert_close(inputs['opt','pool'],outputs['fusion',0])
        for i in [1,2,3]:
            torch.testing.assert_close(inputs['opt',i],outputs['fusion',i])
            torch.testing.assert_close(inputs['sar',i],outputs['sar',i-1])
        for i in range(3):torch.testing.assert_close(inputs['skip',i],outputs['fusion',3-i])
        assert model.auxiliary_target_rates=={'side32':32,'side16':16,'side8':8}
        assert model.auxiliary_weights=={'side32':1.,'side16':1.,'side8':1.}
        assert {k:tuple(v.shape[-2:]) for k,v in model.auxiliary_logits.items()}=={'side32':(2,2),'side16':(4,4),'side8':(8,8)}
        labels=torch.randint(0,3,(2,64,64))
        loss=F.cross_entropy(result,labels)
        for name,side in model.auxiliary_logits.items():
            target=F.interpolate(labels[:,None].float(),size=side.shape[-2:],mode='nearest')[:,0].long()
            loss=loss+model.auxiliary_weights[name]*F.cross_entropy(side,target)
        loss.backward();_all_finite_grads(model);_all_finite_grads(host)
    finally:
        for h in hooks:h.remove()
    model.eval()
    with torch.no_grad():assert model(host,torch.randn(1,3,64,64),torch.randn(1,1,64,64)).shape==(1,3,64,64)
    assert model.auxiliary_logits=={}


def test_sagate_source_gate_head_numerics_and_gradients():
    # Both gates and head are loaded by the existing hash-checking source
    # extractor. Compare with fresh source classes, not an alternate formula.
    g,h,_=sagate_source()
    adapter=SAGateFaithful(3,{'image_size':64}).eval()
    gate=adapter.gates[0]
    ref=g.SAGate(64,64,reduction=16).eval();ref.load_state_dict(gate.state_dict(),strict=True)
    a=torch.randn(2,64,4,4,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    ar=a.detach().clone().requires_grad_();br=b.detach().clone().requires_grad_()
    pair,z=gate([a,b]);refpair,refz=ref([ar,br])
    for actual,want in zip([*pair,z],[*refpair,refz]):torch.testing.assert_close(actual,want,rtol=0,atol=0)
    ga=torch.autograd.grad(sum(t.square().sum() for t in [*pair,z]),(a,b))
    ge=torch.autograd.grad(sum(t.square().sum() for t in [*refpair,refz]),(ar,br))
    for actual,want in zip(ga,ge):torch.testing.assert_close(actual,want,rtol=0,atol=0)
    head=adapter.head
    refhead=h.Head(3,norm_act=nn.SyncBatchNorm,bn_momentum=.1).eval()
    refhead.load_state_dict(head.state_dict(),strict=True)
    lo=torch.randn(2,256,8,8,requires_grad=True);hi=torch.randn(2,2048,2,2,requires_grad=True)
    lr=lo.detach().clone().requires_grad_();hr=hi.detach().clone().requires_grad_()
    pred,aux=head([lo,hi]);pr,au=refhead([lr,hr])
    torch.testing.assert_close(pred,pr,rtol=0,atol=0);torch.testing.assert_close(aux,au,rtol=0,atol=0)
    ga=torch.autograd.grad(pred.square().mean()+aux.square().mean(),(lo,hi))
    ge=torch.autograd.grad(pr.square().mean()+au.square().mean(),(lr,hr))
    for actual,want in zip(ga,ge):torch.testing.assert_close(actual,want,rtol=0,atol=0)


def test_sagate_bmp_original_merge_native_head_aux_and_gradients():
    model=SAGateFaithful(3,{'image_size':64}).train()
    host=EncoderPair('resnet18',seed=16,diagnostic=True).eval()
    assert isinstance(model.head.aspp.map_bn,nn.SyncBatchNorm)
    assert [m.dilation for m in model.head.aspp.map_convs]==[(1,1),(6,6),(12,12),(18,18)]
    assert isinstance(model.head.aspp.leak_relu,nn.LeakyReLU)
    inputs={};gate_inputs={};pairs={};merges={};head_inputs=[];hooks=[]
    def gatehook(index):
        def callback(module,args,value):
            gate_inputs[index]=[t.detach().clone() for t in args[0]]
            pairs[index]=[t.detach().clone() for t in value[0]]
            merges[index]=value[1].detach().clone()
        return callback
    for i,g in enumerate(model.gates):hooks.append(g.register_forward_hook(gatehook(i)))
    for label,encoder in [('opt',host.opt),('sar',host.sar)]:
        for i,stage in enumerate(encoder.stages):hooks.append(stage.register_forward_pre_hook(_snapshot_inputs(inputs,(label,i))))
    hooks.append(model.head.register_forward_pre_hook(lambda m,a:head_inputs.extend([t.detach().clone() for t in a[0]])))
    try:
        logits=model(host,torch.randn(2,3,64,64),torch.randn(2,1,64,64))
        assert logits.shape==(2,3,64,64)
        assert len(merges)==4
        for i in (1,2,3):
            torch.testing.assert_close(inputs['opt',i],pairs[i-1][0])
            torch.testing.assert_close(inputs['sar',i],pairs[i-1][1])
        for i in range(4):
            torch.testing.assert_close(pairs[i][0],F.relu((gate_inputs[i][0]+merges[i])/2),rtol=0,atol=0)
            torch.testing.assert_close(pairs[i][1],F.relu((gate_inputs[i][1]+merges[i])/2),rtol=0,atol=0)
        with torch.no_grad():
            torch.testing.assert_close(head_inputs[0],model.low_project(merges[0]))
            torch.testing.assert_close(head_inputs[1],model.top_project(F.interpolate(merges[3],size=(4,4),mode='bilinear',align_corners=True)))
        assert model.auxiliary_weights=={'aux':.2}
        assert model.auxiliary_align_corners is True
        assert model.auxiliary_logits['aux'].shape==(2,3,4,4)
        target=torch.randint(0,3,(2,64,64))
        loss=F.cross_entropy(logits,target)+.2*F.cross_entropy(F.interpolate(model.auxiliary_logits['aux'],size=(64,64),mode='bilinear',align_corners=True),target)
        loss.backward();_all_finite_grads(model);_all_finite_grads(host)
    finally:
        for h in hooks:h.remove()
    model.eval()
    with torch.no_grad():model(host,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert model.auxiliary_logits=={}


@pytest.mark.parametrize('cls',[ESAFaithful,SAGateFaithful])
def test_interfaces_initialization_and_checkpoint_fail_closed(cls,tmp_path):
    with pytest.raises(ValueError,match='Unknown'):
        cls(3,{'feedback':False})
    with pytest.raises(ValueError,match='multiple'):
        cls(3,{'image_size':65})
    model=cls(3,{'image_size':64})
    hosts=EncoderPair('resnet18',seed=31,diagnostic=True)
    state={'opt':state_hash(hosts.opt),'sar':state_hash(hosts.sar)}
    with pytest.raises(ValueError,match='batch >=2'):
        model(hosts,torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    with pytest.raises(ValueError,match='explicit square'):
        model(hosts,torch.randn(2,3,96,96),torch.randn(2,1,96,96))
    assert state=={'opt':state_hash(hosts.opt),'sar':state_hash(hosts.sar)}
    path=tmp_path/'state.pth';torch.save(model.state_dict(),path)
    record={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'format':'adapted_fusion_state_dict'}
    bad=dict(record,sha256='0'*64)
    with pytest.raises(ValueError,match='SHA256'):model.load_fusion_checkpoint(bad)
    parameter=next(model.parameters());before=parameter.detach().clone()
    with torch.no_grad():parameter.add_(1)
    report=model.load_fusion_checkpoint(record)
    torch.testing.assert_close(parameter,before,rtol=0,atol=0)
    assert report['missing_keys']==[] and report['host_parameters_touched'] is False
    with pytest.raises(ValueError,match='native encoder'):
        model.load_fusion_checkpoint(dict(record,format='native_r101'))
    broken=model.state_dict();broken.pop(next(iter(broken)))
    path=tmp_path/'broken.pth';torch.save(broken,path)
    with pytest.raises(ValueError,match='missing or unexpected'):
        model.load_fusion_checkpoint({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'format':'adapted_fusion_state_dict'})