"""Source fidelity and end-to-end connectivity, not published-accuracy claims."""
import copy
import hashlib

import pytest
import torch
from torch import nn

from rsbench_faithful.ftrans import FTransFaithful
from rsbench_mechanism.backbone import EncoderPair, state_hash
from rsbench_m.pyramid import ftrans_source, _module, _source


@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(2)
    torch.manual_seed(12)
    return FTransFaithful(3,{'image_size':64,'fusion_initialization':'scratch'}).eval()


def test_native_architecture_and_scalar_weights(model):
    native=ftrans_source()
    assert isinstance(model.encoder,native.Encoder)
    assert isinstance(model.decoder,native.DecoderCup)
    assert isinstance(model.segmentation_head,native.SegmentationHead)
    assert [block.attn.mode for block in model.encoder.layer]==['sa']*3+['mba']*6+['sa']*3
    for block in model.encoder.layer:
        assert block.attn.num_attention_heads==12
        assert block.attn.all_head_size==768
        assert block.ffn.fc1.out_features==3072
    for block in model.encoder.layer[3:9]:
        assert [getattr(block.attn,k).item() for k in ('w11','w12','w21','w22')]==[.5]*4
    assert [x.conv2[0].out_channels for x in model.decoder.blocks]==[256,128,64,16]
    assert model.metadata['pretrained_fusion'] is False


def test_source_sff_and_mba_numerical_gradients(model):
    native=ftrans_source()
    # Compare a boundary module and an unmodified fusion-attention block with
    # freshly constructed pinned source modules loaded with identical tensors.
    res=_module('ftrans_resnet',_source('ssrs','FTransUNet/model/vit_seg_modeling_resnet_skip.py'))
    source=res.SqueezeAndExciteFusionAdd(64).eval()
    source.load_state_dict(model.sff[0].state_dict(),strict=True)
    a=torch.randn(1,64,4,4,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    ar=a.detach().clone().requires_grad_();br=b.detach().clone().requires_grad_()
    got=model.sff[0](a,b);want=source(ar,br)
    torch.testing.assert_close(got,want,rtol=0,atol=0)
    ga=torch.autograd.grad(got.square().sum(),(a,b));gb=torch.autograd.grad(want.square().sum(),(ar,br))
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=0,atol=0)
    cfg=copy.deepcopy(native.CONFIGS['R50-ViT-B_16'])
    reference=native.Block(cfg,False,mode='mba').eval()
    block=model.encoder.layer[3]
    reference.load_state_dict(block.state_dict(),strict=True)
    x=torch.randn(1,4,768,requires_grad=True);y=torch.randn_like(x,requires_grad=True)
    xr=x.detach().clone().requires_grad_();yr=y.detach().clone().requires_grad_()
    gx,gy,_=block(x,y);wx,wy,_=reference(xr,yr)
    torch.testing.assert_close(gx,wx,rtol=0,atol=0);torch.testing.assert_close(gy,wy,rtol=0,atol=0)
    grads=torch.autograd.grad(gx.square().mean()+gy.square().mean(),(x,y))
    refs=torch.autograd.grad(wx.square().mean()+wy.square().mean(),(xr,yr))
    for a,b in zip(grads,refs):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_full_graph_feedback_skips_and_gradients(model):
    hosts=EncoderPair('resnet18',seed=42,diagnostic=True).eval()
    original_hashes={k:state_hash(v) for k,v in [('opt',hosts.opt),('sar',hosts.sar)]}
    model.zero_grad(set_to_none=True)
    outputs={};inputs={};sequence=[];handles=[]
    def saveout(key):
        def callback(module,args,out):outputs[key]=out.detach().clone()
        return callback
    def savein(key):
        def callback(module,args):inputs[key]=args[0].detach().clone()
        return callback
    for i,sff in enumerate(model.sff):handles.append(sff.register_forward_hook(saveout(('sff',i))))
    for name,host in [('opt',hosts.opt),('sar',hosts.sar)]:
        for i,stage in enumerate(host.stages):
            handles.append(stage.register_forward_pre_hook(savein((name,i))))
            handles.append(stage.register_forward_hook(saveout((name,i))))
    for i,proj in enumerate(model.skip_project):handles.append(proj.register_forward_pre_hook(savein(('skip',i))))
    for i,block in enumerate(model.encoder.layer):
        handles.append(block.register_forward_hook(lambda m,a,o,i=i:sequence.append(i)))
    x=torch.randn(1,3,64,64);s=torch.randn(1,1,64,64)
    try:
        logits=model(hosts,x,s)
        assert logits.shape==(1,3,64,64)
        assert sequence==list(range(12))
        # Fused optical features continue encoding; auxiliary stream remains its
        # own output. Both deep stages execute, including layer4.
        torch.testing.assert_close(inputs['opt',1],outputs['sff',1])
        torch.testing.assert_close(inputs['opt',2],outputs['sff',2])
        torch.testing.assert_close(inputs['opt',3],outputs['opt',2])
        for i in (1,2,3):torch.testing.assert_close(inputs['sar',i],outputs['sar',i-1])
        for i in (0,1,2):torch.testing.assert_close(inputs['skip',i],outputs['sff',2-i])
        # CE exercises source encoder, all SFF, three skips and all host stages.
        target=torch.randint(0,3,(1,64,64))
        nn.functional.cross_entropy(logits,target).backward()
        for family in [*model.sff,*model.top_project,*model.skip_project,
                       model.patch_embeddings,model.patch_embeddingsd,
                       model.encoder,model.decoder,model.segmentation_head,
                       *hosts.opt.stages,*hosts.sar.stages]:
            grads=[p.grad for p in family.parameters() if p.requires_grad]
            assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
            assert sum(g.abs().sum().item() for g in grads)>0
    finally:
        for h in handles:h.remove()
    assert original_hashes=={k:state_hash(v) for k,v in [('opt',hosts.opt),('sar',hosts.sar)]}
    model.zero_grad(set_to_none=True)


def test_input_and_checkpoint_fail_closed(model,tmp_path):
    with pytest.raises(ValueError,match='Unknown FTrans'):
        FTransFaithful(3,{'hidden':512})
    with pytest.raises(ValueError,match='divisible'):
        FTransFaithful(3,{'image_size':65})
    hosts=EncoderPair('resnet18',diagnostic=True).eval()
    with pytest.raises(ValueError,match='explicit square'):
        model(hosts,torch.randn(1,3,96,96),torch.randn(1,1,96,96))
    original=model.patch_embeddings.weight.detach().clone()
    bad=tmp_path/'bad.npz';bad.write_bytes(b'invalid checkpoint')
    with pytest.raises(ValueError,match='SHA256'):
        model.load_fusion_checkpoint({'path':str(bad),'sha256':'0'*64})
    torch.testing.assert_close(model.patch_embeddings.weight,original,rtol=0,atol=0)

def test_native_npz_loader_matches_author_parameter_mapping(model,tmp_path):
    import numpy as np
    native=ftrans_source()
    arrays={}
    def constant(key,shape,value):
        arrays[key]=np.broadcast_to(np.array(value,dtype=np.float32),shape)
    constant('embedding/kernel',(1,1,1024,768),.001)
    constant('embedding/bias',(768,),.002)
    constant('Transformer/encoder_norm/scale',(768,),1)
    constant('Transformer/encoder_norm/bias',(768,),.003)
    #17 positions = explicit CLS plus4x4; verifies CLS removal without scipy.
    arrays['Transformer/posembed_input/pos_embedding']=np.arange(17*768,dtype=np.float32).reshape(1,17,768)/10000
    for i in range(12):
        base=f'Transformer/encoderblock_{i}/'
        for stem in (native.ATTENTION_Q,native.ATTENTION_K,native.ATTENTION_V,native.ATTENTION_OUT):
            constant(base+stem+'/kernel',(768,768),.0001*(i+1))
            constant(base+stem+'/bias',(768,),.001)
        for stem,shape in [(native.FC_0,(768,3072)),(native.FC_1,(3072,768))]:
            constant(base+stem+'/kernel',shape,.00001)
            constant(base+stem+'/bias',(shape[-1],),.001)
        for stem in (native.ATTENTION_NORM,native.MLP_NORM):
            constant(base+stem+'/scale',(768,),1)
            constant(base+stem+'/bias',(768,),.001)
    constant('conv_root/kernel',(7,7,3,64),.123) # unused original R50 weight
    path=tmp_path/'synthetic-native.npz'
    np.savez_compressed(path,**arrays)
    before=model.top_project[0].weight.detach().clone()
    report=model.load_fusion_checkpoint({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert report['position_cls_removed'] is True
    assert report['position_resize']=='none'
    assert report['unused_source_keys']==['conv_root/kernel']
    assert 'top_project.0.weight' in report['random_parameters']
    assert 'encoder.layer.3.attn.w11' in report['random_parameters']
    assert report['missing_keys']==[]
    torch.testing.assert_close(model.top_project[0].weight,before,rtol=0,atol=0)
    cfg=copy.deepcopy(native.CONFIGS['R50-ViT-B_16'])
    reference=native.Block(cfg,False,mode='mba')
    with np.load(path) as weights:
        reference.load_from(weights,n_block='3')
        expected_position=torch.from_numpy(weights['Transformer/posembed_input/pos_embedding'][:,1:])
    torch.testing.assert_close(model.position_embeddings,expected_position,rtol=0,atol=0)
    for key,value in reference.state_dict().items():
        torch.testing.assert_close(model.encoder.layer[3].state_dict()[key],value,rtol=0,atol=0)
    # A correctly hashed but malformed file fails before any parameter assignment.
    bad=tmp_path/'missing-key.npz';np.savez_compressed(bad,**{'embedding/kernel':arrays['embedding/kernel']})
    before=model.patch_embeddings.weight.detach().clone()
    with pytest.raises(KeyError):
        model.load_fusion_checkpoint({'path':str(bad),'sha256':hashlib.sha256(bad.read_bytes()).hexdigest()})
    torch.testing.assert_close(model.patch_embeddings.weight,before,rtol=0,atol=0)