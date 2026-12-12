import copy
import pytest
import torch
from rsbench_mechanism.pyramid import (build_pyramid,CMFMS4,FTransSFFBridge,PHFAMFGRU,
                                      _resize_position)
from rsbench_m.pyramid import cmf_source

torch.set_num_threads(2)
WIDTHS=(16,32,64,128)

def pyramid(widths=WIDTHS,side=32):
    return [torch.randn(2,c,side//(2**i),side//(2**i),requires_grad=True) for i,c in enumerate(widths)]

def apply(model,a,b):
    model.reset()
    aa,bb,z=[],[],[]
    for i,(x,y) in enumerate(zip(a,b)):
        x,y=model.before_stage(i,x,y)
        x,y,out=model.after_stage(i,x,y)
        aa.append(x);bb.append(y);z.append(out)
    return model.readout(aa,bb,z),aa,bb

@pytest.mark.parametrize('method',['cmf_ms4','ftrans_sff_mba','phf_amf_iconvgru'])
def test_pyramid_contract_and_both_input_gradients(method):
    m=build_pyramid(method,WIDTHS,{'image_size':128}).eval()
    a,b=pyramid(),pyramid()
    out,_,_=apply(m,a,b)
    assert [t.shape for t in out]==[t.shape for t in a]
    sum(t.square().mean() for t in out).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in a+b)
    assert m.regularizers=={}


def test_cmf_source_embedding_output_and_input_gradient_parity():
    m=CMFMS4(WIDTHS,{'image_size':128}).eval()
    embedded=m.cross.embeddings_1
    original=copy.deepcopy(embedded)
    x=torch.randn(2,16,32,32,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    a=embedded(x)
    # Call SHA-pinned class implementation, bypassing only dynamic wrapper.
    b=cmf_source().Channel_Embeddings.forward(original,y)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    a.square().sum().backward();b.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    assert len(m.cross.encoder.layer)==4
    assert len(m.self_attention.encoder.layer)==4


def test_cmf_no_encoder_feedback_and_dynamic_position():
    m=CMFMS4(WIDTHS,{'image_size':128}).eval()
    a,b=pyramid(side=64),pyramid(side=64)
    out,aa,bb=apply(m,a,b)
    assert all(x is y for x,y in zip(aa,a))
    assert all(x is y for x,y in zip(bb,b))
    assert [x.shape for x in out]==[x.shape for x in a]


def test_ftrans_only_optical_feedback_full12_layers_and_shared_position():
    m=FTransSFFBridge(WIDTHS,{'image_size':128}).eval()
    a,b=pyramid(),pyramid()
    out,aa,bb=apply(m,a,b)
    assert all(x is y for x,y in zip(bb,b))
    for i in range(4):
        torch.testing.assert_close(aa[i],m.sff[i](a[i],b[i]),rtol=0,atol=0)
    assert len(m.encoder.layer)==12
    assert m.metadata['bridge_modes']==['sa']*3+['mba']*6+['sa']*3
    assert [n for n,_ in m.named_parameters() if n.endswith('position_embeddings')]==['position_embeddings']
    with torch.no_grad():
        x,y=aa[-1],bb[-1]
        p=m.position_embeddings
        xx=m.dropout(m.patch_opt(x).flatten(2).transpose(1,2)+p)
        yy=m.dropout(m.patch_sar(y).flatten(2).transpose(1,2)+p)
        xx,yy,_=m.encoder(xx,yy)
        expected=(xx+yy).transpose(1,2).reshape_as(x)
        torch.testing.assert_close(out[-1],expected,rtol=0,atol=0)


def test_phf_all_coarse_to_fine_hidden_states_and_source_parity():
    m=PHFAMFGRU(WIDTHS,{'image_size':128}).eval()
    a,b=pyramid(),pyramid()
    out,aa,bb=apply(m,a,b)
    fused=[m.amf[i](m.se_opt[i](a[i]),m.se_sar[i](b[i])) for i in range(4)]
    hidden=m.top(fused[-1]);expected=[hidden]
    for gru,fine in zip(m.gru,reversed(fused[:-1])):
        hidden=gru(torch.nn.functional.interpolate(hidden,size=fine.shape[-2:],mode='bilinear',align_corners=False),fine)
        expected.append(hidden)
    for actual,reference in zip(out,reversed(expected)):
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    out[0].square().mean().backward()
    assert a[-1].grad.abs().sum()>0
    assert b[-1].grad.abs().sum()>0
    assert len(m.gru)==3


def test_dynamic_position_registered_base_is_exact_identity():
    p=torch.randn(1,16,32)
    assert _resize_position(p,4,4) is p
    assert _resize_position(p,8,8).shape==(1,64,32)
    assert build_pyramid('not_a_pyramid',WIDTHS,{}) is None

def test_cmf_complete_source_kernel_native_width_output_and_input_gradient_parity():
    widths=(64,128,256,512)
    m=CMFMS4(widths,{'image_size':128}).eval()
    source=cmf_source()
    config=source.config.get_CTranS_config()
    reference_cross=source.ChannelTransformer_cross(config,False,32,list(widths),[8,4,2,1]).eval()
    reference_self=source.ChannelTransformer(config,False,32,list(widths),[8,4,2,1]).eval()
    reference_cross.load_state_dict(m.cross.state_dict(),strict=True)
    reference_self.load_state_dict(m.self_attention.state_dict(),strict=True)
    a,b=pyramid(widths),pyramid(widths)
    ar=[t.detach().clone().requires_grad_() for t in a]
    br=[t.detach().clone().requires_grad_() for t in b]
    actual=m.readout(a,b,[])
    expected=reference_self(*reference_cross(*ar,*br)[:4])[:4]
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    sum(x.square().mean() for x in actual).backward()
    sum(x.square().mean() for x in expected).backward()
    for x,y in zip(a+b,ar+br):
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
