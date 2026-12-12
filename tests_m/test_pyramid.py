import pytest
import torch
from rsbench_m.pyramid import build, cmf_source, ftrans_source, phf_source, mft_source


@pytest.mark.parametrize('method', ['cmfnet','ftransunet'])
def test_pretrained_not_silently_dropped(method):
    with pytest.raises(ValueError, match='pretrained weights'):
        build(method, {'num_classes': 7})


def test_mft_rejects_rgb_dense_protocol():
    with pytest.raises(ValueError, match='HSI spectral depth'):
        build('mft', {'in_channels': [3,1], 'image_size':256})


def test_phf_complete_graph_backward_and_exact_native_output():
    torch.manual_seed(2026)
    wrapper = build('phfnet', {'in_channels':[3,1], 'num_classes':7})
    wrapper.train()
    a=torch.randn(2,3,32,32); b=torch.randn(2,1,32,32)
    native=phf_source().PHFNet(3,1,7)
    native.load_state_dict(wrapper.model.state_dict())
    y=wrapper(a,b)
    torch.testing.assert_close(y,native(a,b),rtol=0,atol=0)
    torch.nn.functional.cross_entropy(y,torch.zeros(2,32,32,dtype=torch.long)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapper.parameters())
    assert len(wrapper.model.innerfusion)==4 and len(wrapper.model.fuse_3x3convs)==3


def test_mft_complete_patch_graph_backward():
    wrapper=build('mft', {'in_channels':[16,1], 'image_size':11,'num_classes':7})
    y=wrapper(torch.randn(2,16,11,11),torch.randn(2,1,11,11))
    assert y.shape==(2,7)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapper.parameters())
    assert len(wrapper.model.ca.layer)==2
    assert wrapper.model.position_embeddings.shape==(1,5,64)


def test_cmf_cross_then_self_contract():
    # Complete scale structure with author widths/patches. Lower input grid
    # for this isolated mechanism test does not stand in for full-model test.
    mod=cmf_source()
    cfg=mod.config.get_CTranS_config()
    channels=[64,128,256,512]
    cross=mod.ChannelTransformer_cross(cfg, False,32,channel_num=channels,patchSize=[16,8,4,2])
    own=mod.ChannelTransformer(cfg,False,32,channel_num=channels,patchSize=[16,8,4,2])
    xs=[torch.randn(2,c,32//(2**i),32//(2**i)) for i,c in enumerate(channels)]
    ys=[torch.randn_like(x) for x in xs]
    mixed=cross(*xs,*ys)
    assert len(mixed)==9
    outputs=own(*mixed[:4])
    assert all(y.shape==x.shape for x,y in zip(xs,outputs[:4]))
    sum(y.square().mean() for y in outputs[:4]).backward()
    assert any(p.grad is not None for p in cross.parameters())
    assert any(p.grad is not None for p in own.parameters())


def test_ftrans_depth_feedback_and_native_attention_backward():
    mod=ftrans_source()
    cfg=mod.CONFIGS['R50-ViT-B_16']
    assert cfg.resnet.num_layers==(3,4,9)
    # Assert concrete 3/6/3 mode routing using author encoder, with feature width
    # reduced only for isolated operator execution; full native graph tested separately.
    import copy
    small=copy.deepcopy(cfg)
    small.hidden_size=24; small.transformer.mlp_dim=48; small.transformer.num_heads=3
    encoder=mod.Encoder(small,False)
    assert [x.attn.mode for x in encoder.layer]==['sa']*3+['mba']*6+['sa']*3
    x,y,_=encoder(torch.randn(2,4,24),torch.randn(2,4,24))
    (x.square().mean()+y.square().mean()).backward()
    assert any(p.grad is not None for p in encoder.parameters())
