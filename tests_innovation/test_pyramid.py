"""Innovative source operators, real host feedback and absence of paper decoders."""
import ast
import copy
import types
import gc

import pytest
import torch
from torch import nn

from rsbench_innovation.pyramid import CMFInnovation, FTransInnovation, CombinedSqueezeExcitation
from rsbench_mechanism.backbone import EncoderPair, state_hash
from rsbench_m.pyramid import cmf_source, ftrans_source, _source, _module


def _paper_oracle(reference):
    """Independent paper oracle: textual target-specific substitution in source.

    This deliberately does not import/call the production AST swap helper.
    """
    native=cmf_source()
    source=_source('ssrs','CMFNet/Utils/CMFNet.py')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='Attention_org_cross')
    fn=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    text=ast.unparse(fn)
    changes=0
    for i in range(1,5):
        old='context_layer'+str(i)+' = torch.matmul(attention_probs'+str(i)+', multi_head_V)'
        new='context_layer'+str(i)+' = torch.matmul(attention_probs'+str(i)+', multi_head_Vd)'
        assert text.count(old)==1
        text=text.replace(old,new);changes+=1
        old='context_layerd'+str(i)+' = torch.matmul(attention_probsd'+str(i)+', multi_head_Vd)'
        new='context_layerd'+str(i)+' = torch.matmul(attention_probsd'+str(i)+', multi_head_V)'
        assert text.count(old)==1
        text=text.replace(old,new);changes+=1
    assert changes==8
    ns=dict(native.Attention_org_cross.forward.__globals__)
    exec(compile(text,'<independent-paper-opposite-V-oracle>','exec'),ns)
    for block in reference.encoder.layer:
        block.channel_attn.forward=types.MethodType(ns['forward'],block.channel_attn)
    return reference


def _assert_pyramid(features, size, batch=1):
    assert len(features) == 4
    assert [tuple(x.shape) for x in features] == [
        (batch, c, size // stride, size // stride)
        for c, stride in zip((64, 128, 256, 512), (4, 8, 16, 32))]


def _no_prediction_modules(model):
    forbidden = {'DecoderCup', 'SegmentationHead', 'SourceDecoder', 'FPNHead'}
    assert not any(type(module).__name__ in forbidden for module in model.modules())
    assert not any(any(word in name.lower() for word in
                       ('classifier', 'segmentation_head', 'decoder', 'aux_head')) for name, _ in model.named_modules())


def test_cmf_paper_cross_attention_outputs_and_input_gradients():
    torch.set_num_threads(2)
    model = CMFInnovation(6, {'image_size':64}).eval()
    native = cmf_source()
    reference = native.ChannelTransformer_cross(
        native.config.get_CTranS_config(), False, 16, [64,128,256,512], [8,4,2,1]).eval()
    original = reference.state_dict()
    original.update(model.cross.state_dict())
    reference.load_state_dict(original, strict=True)
    for block in model.cross.encoder.layer:
        assert len(block.channel_attn.keyd)==1
        assert len(block.channel_attn.query1)==4
    _paper_oracle(reference)
    shapes = [(64,16), (128,8), (256,4), (512,2)] * 2
    inputs = [torch.randn(1,c,s,s,requires_grad=True) for c,s in shapes]
    source = [x.detach().clone().requires_grad_() for x in inputs]
    got = model.cross(*inputs)[:4]
    want = reference(*source)[:4]
    for actual, expected in zip(got,want):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    grads = torch.autograd.grad(sum(x.square().mean() for x in got),inputs)
    refs = torch.autograd.grad(sum(x.square().mean() for x in want),source)
    for actual,expected in zip(grads,refs):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    _no_prediction_modules(model)


def test_cmf_four_scale_residual_interface_and_both_modalities():
    torch.set_num_threads(2)
    hosts = EncoderPair('resnet18', diagnostic=True).eval()
    before = state_hash(hosts)
    model = CMFInnovation(6,{'image_size':64}).eval()
    assert state_hash(hosts) == before
    raw, enhanced, contexts = {}, {}, {}
    handles = [hosts.opt.stages[i].register_forward_hook(
        lambda module,args,out,i=i:raw.update({i:out})) for i in range(4)]
    handles.append(model.self_attention.register_forward_hook(
        lambda module,args,out:enhanced.update({i:out[i] for i in range(4)})))
    handles.append(model.cse.register_forward_hook(
        lambda module,args,out:contexts.update(input=args,output=out)))
    a = torch.randn(1,3,64,64,requires_grad=True)
    b = torch.randn(1,1,64,64,requires_grad=True)
    try:
        outputs = model.forward_features(hosts,a,b)
        _assert_pyramid(outputs,64)
        for i in range(4):
            expected=raw[i]+enhanced[i]
            if i==3:
                expected=expected+torch.nn.functional.interpolate(
                    contexts['output'],size=expected.shape[-2:],mode='bilinear',align_corners=False)
            torch.testing.assert_close(outputs[i],expected,rtol=0,atol=0)
        assert contexts['input'][0].shape==(1,512,1,1)
        sum(x.square().mean() for x in outputs).backward()
        assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
        for host in (hosts.opt,hosts.sar):
            for stage in host.stages:
                assert stage[-1].conv2.weight.grad is not None
        for component in (model.cross,model.self_attention,model.cse):
            grads = [p.grad for p in component.parameters() if p.requires_grad]
            assert grads and all(x is not None and torch.isfinite(x).all() for x in grads)
        assert model.metadata['unused_source_pruning']['removed_parameter_count'] > 0
        assert isinstance(model.cse,CombinedSqueezeExcitation) and isinstance(model.top_pool,nn.MaxPool2d)
    finally:
        for handle in handles:handle.remove()
    assert state_hash(hosts) == before
    _no_prediction_modules(model)


@pytest.fixture(scope='module')
def ftrans():
    torch.set_num_threads(2)
    model = FTransInnovation(6,{'image_size':64}).eval()
    yield model
    del model
    gc.collect()


def test_ftrans_native_fusion_blocks_and_no_decoder(ftrans):
    assert [block.attn.mode for block in ftrans.encoder.layer] == ['sa']*3+['mba']*6+['sa']*3
    assert ftrans.position_embeddings.shape == (1,16,768)
    for block in ftrans.encoder.layer:
        assert block.attn.num_attention_heads == 12
        assert block.attn.all_head_size == 768
        assert block.ffn.fc1.out_features == 3072
    for block in ftrans.encoder.layer[3:9]:
        assert [getattr(block.attn,key).item() for key in ('w11','w12','w21','w22')] == [.5]*4
    assert [(m.in_channels,m.out_channels) for m in ftrans.output_project] == [(768,256),(768,512)]
    assert ftrans.patch_embeddings.in_channels==ftrans.patch_embeddingsd.in_channels==512
    assert not hasattr(ftrans,'top_project')
    _no_prediction_modules(ftrans)


def test_ftrans_source_sff_mba_numerical_and_gradient_parity(ftrans):
    native = ftrans_source()
    res = _module('ftrans_resnet',_source('ssrs','FTransUNet/model/vit_seg_modeling_resnet_skip.py'))
    reference_sff = res.SqueezeAndExciteFusionAdd(64).eval()
    reference_sff.load_state_dict(ftrans.sff[0].state_dict())
    inputs = [torch.randn(1,64,4,4,requires_grad=True) for _ in range(2)]
    refs = [x.detach().clone().requires_grad_() for x in inputs]
    got=ftrans.sff[0](*inputs)
    expected=reference_sff(*refs)
    torch.testing.assert_close(got,expected,rtol=0,atol=0)
    for actual,want in zip(torch.autograd.grad(got.square().mean(),inputs),
                           torch.autograd.grad(expected.square().mean(),refs)):
        torch.testing.assert_close(actual,want,rtol=0,atol=0)
    reference = native.Block(copy.deepcopy(native.CONFIGS['R50-ViT-B_16']),False,mode='mba').eval()
    block=ftrans.encoder.layer[3]
    reference.load_state_dict(block.state_dict())
    inputs=[torch.randn(1,4,768,requires_grad=True) for _ in range(2)]
    refs=[x.detach().clone().requires_grad_() for x in inputs]
    got=block(*inputs)[:2];expected=reference(*refs)[:2]
    for actual,want in zip(got,expected):torch.testing.assert_close(actual,want,rtol=0,atol=0)
    for actual,want in zip(torch.autograd.grad(sum(x.square().mean() for x in got),inputs),
                           torch.autograd.grad(sum(x.square().mean() for x in expected),refs)):
        torch.testing.assert_close(actual,want,rtol=0,atol=0)


def test_ftrans_complete_host_graph_feedback_and_deep_bridges(ftrans):
    hosts = EncoderPair('resnet18',diagnostic=True).eval()
    before=state_hash(hosts)
    ftrans.zero_grad(set_to_none=True)
    outputs,inputs,called={}, {}, []
    handles=[]
    def out(key):
        def save(module,args,value):outputs[key]=value.detach().clone()
        return save
    def inp(key):
        def save(module,args):inputs[key]=args[0].detach().clone()
        return save
    for i,layer in enumerate(ftrans.sff):handles.append(layer.register_forward_hook(out(('sff',i))))
    for stream in ('opt','sar'):
        for i,stage in enumerate(getattr(hosts,stream).stages):
            handles.extend([stage.register_forward_hook(out((stream,i))),
                            stage.register_forward_pre_hook(inp((stream,i)))])
    for i,block in enumerate(ftrans.encoder.layer):
        handles.append(block.register_forward_hook(lambda m,a,o,i=i:called.append(i)))
    a=torch.randn(1,3,64,64);b=torch.randn(1,1,64,64)
    try:
        features=ftrans.forward_features(hosts,a,b)
        _assert_pyramid(features,64)
        assert called==list(range(12))
        torch.testing.assert_close(features[0].detach(),outputs['sff',1])
        torch.testing.assert_close(features[1].detach(),outputs['sff',2])
        torch.testing.assert_close(inputs['opt',1],outputs['sff',1])
        torch.testing.assert_close(inputs['opt',2],outputs['sff',2])
        torch.testing.assert_close(inputs['opt',3],outputs['opt',2])
        for i in (1,2,3):torch.testing.assert_close(inputs['sar',i],outputs['sar',i-1])
        sum(x.square().mean() for x in features).backward()
        for family in [*ftrans.sff,*ftrans.output_project,
                       ftrans.patch_embeddings,ftrans.patch_embeddingsd,ftrans.encoder,
                       *hosts.opt.stages,*hosts.sar.stages]:
            grads=[p.grad for p in family.parameters() if p.requires_grad]
            assert grads and all(x is not None and torch.isfinite(x).all() for x in grads)
            assert sum(x.abs().sum().item() for x in grads)>0
    finally:
        for handle in handles:handle.remove()
    assert before==state_hash(hosts)
    ftrans.zero_grad(set_to_none=True)


def test_pyramid_options_and_shapes_fail_closed(ftrans):
    for cls in (CMFInnovation,FTransInnovation):
        with pytest.raises(ValueError,match='Unknown'):cls(6,{'decoder':'native'})
        with pytest.raises(ValueError,match='integer'):cls(6,{'image_size':64.0})
        with pytest.raises(ValueError,match='divisible'):cls(6,{'image_size':65})
    hosts=EncoderPair('resnet18',diagnostic=True).eval()
    with pytest.raises(ValueError,match='registered'):
        ftrans.forward_features(hosts,torch.randn(1,3,96,96),torch.randn(1,1,96,96))


def test_cmf_pruned_train_graph_matches_source_with_dropout_disabled():
    """Check train-mode BN/output/parameter gradients, isolate stochastic masks.

    Removing discarded auxiliary dropout calls changes global RNG consumption;
    setting p=0 compares the deterministic training operators themselves.
    """
    torch.set_num_threads(2)
    model=CMFInnovation(6,{'image_size':64}).train()
    native=cmf_source()
    config=native.config.get_CTranS_config()
    cross=native.ChannelTransformer_cross(config,False,16,[64,128,256,512],[8,4,2,1]).train()
    multiscale=native.ChannelTransformer(config,False,16,[64,128,256,512],[8,4,2,1]).train()
    _paper_oracle(cross)
    for source,adapted in ((cross,model.cross),(multiscale,model.self_attention)):
        state=source.state_dict();state.update(adapted.state_dict());source.load_state_dict(state)
    for component in (model,cross,multiscale):
        for module in component.modules():
            if isinstance(module,nn.Dropout):module.p=0
    shapes=[(64,16),(128,8),(256,4),(512,2)]*2
    inputs=[torch.randn(2,c,s,s,requires_grad=True) for c,s in shapes]
    refs=[x.detach().clone().requires_grad_() for x in inputs]
    got=model.self_attention(*model.cross(*inputs)[:4])[:4]
    expected=multiscale(*cross(*refs)[:4])[:4]
    for actual,want in zip(got,expected):torch.testing.assert_close(actual,want,rtol=0,atol=0)
    p=model.cross.encoder.layer[0].channel_attn.keyd[0].weight
    pr=cross.encoder.layer[0].channel_attn.keyd[0].weight
    grads=torch.autograd.grad(sum(x.square().mean() for x in got),[*inputs,p])
    expected_grads=torch.autograd.grad(sum(x.square().mean() for x in expected),[*refs,pr])
    for actual,want in zip(grads,expected_grads):torch.testing.assert_close(actual,want,rtol=0,atol=0)
    assert model.metadata['unused_source_pruning']['removed_parameter_count']==7844480


