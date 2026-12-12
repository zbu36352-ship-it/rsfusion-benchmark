"""CPU parity against untouched upstream AST classes and actual MMCV/MMEngine."""
import ast
from abc import ABCMeta, abstractmethod
from pathlib import Path
import typing
import warnings

import pytest
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

from rsbench_faithful_v2.heads import UPerHead, FCNAuxHead, SOURCE_METADATA
import rsbench_faithful_v2.heads as heads


torch.set_num_threads(2)


def _original_classes():
    # Production implements a narrow subset; reference executes complete
    # upstream class bodies without rewriting forward or initialization.
    # Only framework registry/dependency setup is supplied in this namespace.
    namespace={'torch':torch,'nn':nn,'Tensor':Tensor,'BaseModule':BaseModule,
               'ABCMeta':ABCMeta,'abstractmethod':abstractmethod,'List':typing.List,
               'Tuple':typing.Tuple,'SampleList':list,'ConfigType':dict,
               'warnings':warnings,'ConvModule':ConvModule,'resize':F.interpolate,
               'build_loss':lambda cfg:nn.Identity(),
               'build_pixel_sampler':lambda *a,**k:None,'accuracy':lambda *a,**k:None}
    path=Path(heads.__file__).parent/'vendor_heads'
    for file,names in [('decode_head.py',{'BaseDecodeHead'}),('psp_head.py',{'PPM'}),
                       ('uper_head.py',{'UPerHead'}),('fcn_head.py',{'FCNHead'})]:
        tree=ast.parse((path/file).read_text())
        classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in names]
        assert len(classes)==len(names)
        for node in classes:node.decorator_list=[]  # registration is not a numerical operator
        exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),str(path/file),'exec'),namespace)
    return namespace


def _pair(kind,widths,channels,classes=6,dropout=.1):
    native=_original_classes()
    seed=9041
    torch.manual_seed(seed)
    actual=(UPerHead(widths,classes,channels=channels,dropout=dropout) if kind=='uper'
            else FCNAuxHead(widths,classes,channels=channels,dropout=dropout))
    torch.manual_seed(seed)
    opts=dict(in_channels=list(widths) if kind=='uper' else widths,channels=channels,num_classes=classes,
              in_index=[0,1,2,3] if kind=='uper' else 2,dropout_ratio=dropout,
              norm_cfg=dict(type='SyncBN',requires_grad=True),align_corners=False)
    ref=(native['UPerHead'](pool_scales=(1,2,3,6),**opts) if kind=='uper'
         else native['FCNHead'](num_convs=1,concat_input=False,**opts))
    ref.init_weights()
    # This also tests constructor ordering and the externally applied native
    # BaseModule initialization, rather than copying our initialized weights.
    assert set(actual.state_dict())==set(ref.state_dict())
    for key,value in actual.state_dict().items():
        torch.testing.assert_close(value,ref.state_dict()[key],rtol=0,atol=0,msg=key)
    return actual,ref


@pytest.mark.parametrize('training',[False,True])
def test_uper_forward_input_parameter_gradients_and_running_stats_match_source(training):
    widths=(8,16,24,32)
    actual,ref=_pair('uper',widths,channels=12)
    actual.train(training);ref.train(training)
    shapes=[(2,c,h,w) for c,h,w in zip(widths,[13,7,4,2],[17,9,5,3])]
    a=[torch.randn(shape,requires_grad=True) for shape in shapes]
    b=[x.detach().clone().requires_grad_() for x in a]
    torch.manual_seed(901);out=actual(a)
    torch.manual_seed(901);expected=ref(b)
    assert out.shape==(2,6,13,17)
    torch.testing.assert_close(out,expected,rtol=0,atol=0)
    out.square().mean().backward();expected.square().mean().backward()
    for x,y in zip(a,b):
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    for name,p in actual.named_parameters():
        torch.testing.assert_close(p.grad,dict(ref.named_parameters())[name].grad,rtol=0,atol=0,msg=name)
    for name,buffer in actual.named_buffers():
        torch.testing.assert_close(buffer,dict(ref.named_buffers())[name],rtol=0,atol=0,msg=name)
    norms=[x for x in actual.modules() if isinstance(x,nn.SyncBatchNorm)]
    assert len(norms)==12 and all(x.eps==1e-5 and x.momentum==.1 for x in norms)
    assert all(not m.conv.bias for m in actual.modules() if isinstance(m,ConvModule))
    assert actual.lateral_convs[0].activate.inplace is False
    assert actual.fpn_convs[0].activate.inplace is False
    assert actual.psp_modules[0][1].activate.inplace is True


@pytest.mark.parametrize('training',[False,True])
def test_auxiliary_oneconv_no_concat_logits_gradients_and_initialization_match_source(training):
    actual,ref=_pair('fcn',24,channels=16)
    actual.train(training);ref.train(training)
    x=torch.randn(2,24,5,7,requires_grad=True);y=x.detach().clone().requires_grad_()
    torch.manual_seed(922);a=actual(x)
    torch.manual_seed(922);b=ref([None,None,y,None])
    assert a.shape==(2,6,5,7)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    a.square().mean().backward();b.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    for name,p in actual.named_parameters():
        torch.testing.assert_close(p.grad,dict(ref.named_parameters())[name].grad,rtol=0,atol=0,msg=name)
    assert len(actual.convs)==1 and actual.concat_input is False
    assert not hasattr(actual,'conv_cat')
    actual.eval()
    with torch.no_grad():torch.testing.assert_close(actual(x),actual([None,None,x,None]),rtol=0,atol=0)


def test_native_width_contracts_ppm_batch1_behavior_and_source_lock():
    for widths in [(96,192,384,768),(192,384,768,1536)]:
        head=UPerHead(widths,6)
        assert head.channels==256 and list(head.psp_modules.pool_scales)==[1,2,3,6]
        assert head.psp_modules[0][1].conv.in_channels==widths[-1]
        assert head.fpn_bottleneck.conv.in_channels==1024
        assert head.conv_seg.weight.std().item()==pytest.approx(.01,rel=.1)
        assert torch.count_nonzero(head.conv_seg.bias)==0
    head=UPerHead((8,16,24,32),6,channels=12).train()
    # Source global PPM produces BxCx1x1, so one training sample on a local
    # process cannot use batch statistics. We preserve this failure rather
    # than silently substituting GN or eval normalization.
    with pytest.raises(ValueError,match='more than 1 value'):
        head([torch.randn(1,c,s,s) for c,s in zip((8,16,24,32),(16,8,4,2))])
    with pytest.raises(ValueError,match='align_corners'):
        UPerHead((8,16,24,32),6,align_corners=True)
    with pytest.raises(ValueError,match='four positive'):
        UPerHead((8,16,24),6)
    with pytest.raises(ValueError,match='batch/channel'):
        UPerHead((8,16,24,32),6,channels=12)([torch.randn(2,8,4,4)]*4)
    assert SOURCE_METADATA['version']=='v1.2.2'
    assert SOURCE_METADATA['license']=='Apache-2.0'
    assert SOURCE_METADATA['normalization'].startswith('actual torch SyncBatchNorm')
