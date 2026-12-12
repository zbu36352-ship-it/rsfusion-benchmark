import pytest
import torch
from torch import nn
from rsbench_mechanism.query import MFTQuerySchedule,build_query
from rsbench_m.pyramid import mft_source


def test_query_matches_native_tokenization_encoder_outputs_and_input_gradients():
    torch.set_num_threads(2)
    native=mft_source().MFT(16,64,64,3,False).double().eval()
    # Isolate original fusion by bypassing replaced native HSI/aux stems.
    native.conv5=nn.Identity();native.conv6=nn.Identity();native.lidarConv=nn.Identity();native.out3=nn.Identity()
    ours=MFTQuerySchedule([64]*4).double().eval()
    with torch.no_grad():
        for conv in (ours.optical_project,ours.sar_project):
            conv.weight.copy_(torch.eye(64,dtype=torch.double).view(64,64,1,1));conv.bias.zero_()
        ours.cls_project.weight.copy_(torch.eye(64,dtype=torch.double));ours.cls_project.bias.zero_()
        for name in ('token_wA','token_wV','token_wA_L','token_wV_L','position_embeddings'):
            getattr(ours,name).copy_(getattr(native,name))
        ours.ca.load_state_dict(native.ca.state_dict())
    x=torch.randn(2,64,11,11,dtype=torch.double,requires_grad=True)
    y=torch.randn_like(x,requires_grad=True)
    expected=native(x,y)
    actual=ours.classification_readout([x]*4,[y]*4)
    torch.testing.assert_close(actual,expected)
    ga=torch.autograd.grad(actual.square().mean(),(x,y),retain_graph=True)
    gb=torch.autograd.grad(expected.square().mean(),(x,y))
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b)


def test_query_output_host_width_and_no_dense_permission():
    m=build_query('mft_query_patch',[96,192,384,768])
    a=torch.randn(2,768,4,6,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    z=m.classification_readout([a]*4,[b]*4)
    assert z.shape==(2,768)
    z.square().mean().backward()
    assert m.optical_project.weight.grad is not None and m.sar_project.weight.grad is not None
    assert not m.manifest['dense_eligible']
    feats=m.readout([a]*4,[b]*4,[None]*4)
    vector=m.classification_readout_from_features(feats)
    assert vector.shape==(2,768)
    with pytest.raises(RuntimeError,match='before classification'):
        m.classification_readout_from_features(feats)
    with pytest.raises(ValueError,match='not implemented'):
        build_query('mft_query_dense',[96,192,384,768])
    with pytest.raises(ValueError,match='dense'):
        MFTQuerySchedule([64]*4,{'task':'segmentation'})
