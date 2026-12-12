"""Source fusion parity, exact sliding queries and registered center alignment."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from rsbench_faithful.mft import MFTFaithful
from rsbench_faithful.data import QueryCenters
from rsbench_mechanism.backbone import EncoderPair
from rsbench_m.pyramid import mft_source


torch.set_num_threads(2)


class _SqueezeSpectralAxis(nn.Module):
    def forward(self, x): return x.squeeze(1)


def test_mft_exact_author_fusion_output_and_feature_parameter_gradients_without_spectral_stems():
    torch.manual_seed(451)
    model=MFTFaithful(6, {'query_patch_size':64}).eval()
    native=mft_source().MFT(16,9,1,6,False).eval()
    # Bypass original Conv3D/HetConv/aux CNN only. Native tokenizer forward,
    # unusual eight heads, two blocks, residuals and 64->K out3 remain intact.
    native.conv5=_SqueezeSpectralAxis();native.conv6=nn.Identity();native.lidarConv=nn.Identity()
    names=('token_wA','token_wV','token_wA_L','token_wV_L','position_embeddings')
    with torch.no_grad():
        for name in names:getattr(native,name).copy_(getattr(model.query,name))
    native.ca.load_state_dict(model.query.ca.state_dict(),strict=True)
    native.out3.load_state_dict(model.classifier.state_dict(),strict=True)
    left_proj=copy.deepcopy(model.query.optical_project)
    right_proj=copy.deepcopy(model.query.sar_project)
    a=torch.randn(2,512,11,11,requires_grad=True)
    b=torch.randn(2,512,11,11,requires_grad=True)
    aa=a.detach().clone().requires_grad_();bb=b.detach().clone().requires_grad_()
    expected=native(left_proj(aa),right_proj(bb))
    actual=model.classifier(model.query.classification_readout([a]*4,[b]*4))
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.square().mean().backward();expected.square().mean().backward()
    for x,y in [(a,aa),(b,bb)]:
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    for name in names:
        torch.testing.assert_close(getattr(model.query,name).grad,getattr(native,name).grad,rtol=0,atol=0)
    for left,right in [(model.query.ca,native.ca),(model.classifier,native.out3),
                       (model.query.optical_project,left_proj),(model.query.sar_project,right_proj)]:
        for (name,x),(other,y) in zip(left.named_parameters(),right.named_parameters()):
            assert name==other
            torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    assert isinstance(model.query.cls_project,nn.Identity)
    assert model.classifier.in_features==64 and model.classifier.out_features==6
    assert len(model.query.ca.layer)==2
    assert model.classifier.bias.detach().std()<1e-5
    for record in (model.query.token_wA,model.query.token_wV,model.query.token_wA_L,model.query.token_wV_L):
        assert record.grad is not None


def test_mft_sliding_matches_every_independently_extracted_raw_patch_not_cls_broadcast():
    torch.manual_seed(71)
    encoders=EncoderPair('resnet18',diagnostic=True).eval()
    sliding=MFTFaithful(6,{'query_patch_size':64,'query_chunk_size':2},sliding=True).eval()
    patch=MFTFaithful(6,{'query_patch_size':64},sliding=False).eval()
    patch.load_state_dict(sliding.state_dict(),strict=True)
    optical=torch.tensor([[[[-7.,7.]],[[2.,-3.]],[[8.,-5.]]]])
    sar=torch.tensor([[[[0.,10.]]]])
    a=F.pad(optical,(32,31,32,31),mode='replicate')
    b=F.pad(sar,(32,31,32,31),mode='replicate')
    with torch.no_grad():
        dense=sliding(encoders,optical,sar)
        expected=torch.stack([patch(encoders,a[...,0:64,x:x+64],b[...,0:64,x:x+64])[0]
                              for x in range(2)],dim=1).reshape(1,6,1,2)
    assert dense.shape==(1,6,1,2)
    torch.testing.assert_close(dense,expected,rtol=1e-5,atol=1e-6)
    assert not torch.equal(expected[...,0],expected[...,1])
    # Changing chunking is a numerical batching choice, not changing the queries.
    sliding.chunk_size=1
    with torch.no_grad():solo=sliding(encoders,optical,sar)
    torch.testing.assert_close(solo,expected,rtol=1e-5,atol=1e-6)


def test_mft_rejects_degenerate_original_context_and_dense_training():
    with pytest.raises(ValueError,match='Nondegenerate'):
        MFTFaithful(6,{'query_patch_size':11})
    model=MFTFaithful(6,{'query_patch_size':64},sliding=True)
    encoders=EncoderPair('resnet18',diagnostic=True).eval()
    a,b=torch.randn(1,3,1,2),torch.randn(1,1,1,2)
    with pytest.raises(ValueError,match='inference-only'):model(encoders,a,b)
    model.eval();encoders.train()
    with pytest.raises(ValueError,match='model.eval'):model(encoders,a,b)
    patch=MFTFaithful(6,{'query_patch_size':64})
    with pytest.raises(ValueError,match='context differs'):
        patch(encoders,torch.randn(2,3,96,96),torch.randn(2,1,96,96))


class _AlignedTiles(Dataset):
    def __len__(self):return 2
    def __getitem__(self,i):
        raw=torch.arange(64).reshape(8,8).float()+100*i
        a=torch.stack([raw,raw+1000,raw+2000])
        b=(raw+3000)[None]
        target=torch.arange(64).reshape(8,8).long()
        if i==1:target[:2,:2]=255
        return a,b,target,'tile'+str(i)


def _query_cfg():
    return {'seed':2026,'train_crop':64,'mechanism':{'query_patch_size':64},
            'query_sampling':{'train_queries_per_tile':12,'eval_stride':3,
                              'padding':'replicate','split_context':'within_manifest_tile_only'}}


def _assert_registered_center(sample,source):
    a,b,label,key=sample
    basekey,coords=key.split(':query=');y,x=map(int,coords.split(','))
    i=int(basekey.removeprefix('tile'))
    aa,bb,tt,_=source[i]
    assert a.shape==(3,64,64) and b.shape==(1,64,64)
    torch.testing.assert_close(a[:,32,32],aa[:,y,x],rtol=0,atol=0)
    torch.testing.assert_close(b[:,32,32],bb[:,y,x],rtol=0,atol=0)
    assert label.item()==tt[y,x].item()
    # The source tile and its own edge values are the only accessed context.
    torch.testing.assert_close(a[:,0,0],aa[:,0,0],rtol=0,atol=0)
    torch.testing.assert_close(a[:,-1,-1],aa[:,-1,-1],rtol=0,atol=0)


def test_query_training_multiple_centers_deterministic_epoch_sampling_and_label_alignment():
    base=_AlignedTiles();cfg=_query_cfg()
    first=QueryCenters(base,cfg,'train',epoch=0)
    replay=QueryCenters(base,cfg,'train',epoch=0)
    next_epoch=QueryCenters(base,cfg,'train',epoch=1)
    assert len(first)==24
    keys=[first[i][-1] for i in range(len(first))]
    assert len(set(keys[:12]))>1 and len(set(keys[12:]))>1
    assert keys==[replay[i][-1] for i in range(len(replay))]
    assert keys!=[next_epoch[i][-1] for i in range(len(next_epoch))]
    for i in range(len(first)):
        _assert_registered_center(first[i],base)
        assert first[i][2]!=255  # only valid train centers are sampled
        for x,y in zip(first[i][:3],replay[i][:3]):torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_query_eval_grid_is_fixed_across_epochs_and_padding_is_tile_local():
    base=_AlignedTiles();cfg=_query_cfg()
    val=QueryCenters(base,cfg,'val',epoch=0)
    later=QueryCenters(base,cfg,'val',epoch=8)
    expected=[(i,y,x) for i in range(2) for y in (1,4,7) for x in (1,4,7)]
    assert val.centers==expected and later.centers==expected
    assert len(val)==18
    for i in range(len(val)):
        _assert_registered_center(val[i],base)
        assert val[i][-1]==later[i][-1]
        for x,y in zip(val[i][:3],later[i][:3]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    cfg['query_sampling']['eval_stride']=99
    with pytest.raises(ValueError,match='no registered centers'):QueryCenters(base,cfg,'val')


def test_query_loader_disables_precrop_without_mutating_protocol_and_keeps_training_augmentation(monkeypatch):
    from rsbench_faithful import data
    cfg=_query_cfg()
    cfg.update({'manifests':{'train':'unused-train.csv'},'workers':0,'microbatch':2})
    original=copy.deepcopy(cfg);calls=[]
    def paired(manifest,base_cfg,train=False):
        calls.append((manifest,base_cfg,train))
        return _AlignedTiles()
    monkeypatch.setattr(data,'PairedDataset',paired)
    loader=data.make_loader(cfg,'train',epoch=3)
    assert cfg==original
    manifest,base_cfg,train=calls[0]
    assert manifest=='unused-train.csv' and train is True
    assert base_cfg is not cfg and base_cfg['train_crop'] is None
    assert base_cfg['mechanism']['query_patch_size']==64
    assert loader.dataset.base.task=='segmentation'
    a,b,label,keys=next(iter(loader))
    assert a.shape==(2,3,64,64) and b.shape==(2,1,64,64) and label.shape==(2,)
    assert all(':query=' in key for key in keys)
