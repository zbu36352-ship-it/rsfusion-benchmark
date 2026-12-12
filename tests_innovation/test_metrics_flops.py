import json
import math
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.metrics import Confusion
from rsbench_innovation.flops_ops import Counter, coordinate_work
from rsbench_innovation.flops import module_scopes, idwt_haar_flops, scan_flops
import numpy as np


def metric_from_labels(y,p,classes=3):
    m=Confusion(classes)
    logits=F.one_hot(torch.tensor(p),classes).float()
    m.update(logits,torch.tensor(y))
    return m


def test_dataset_metrics_known_confusion():
    m=Confusion(3);m.matrix=torch.tensor([[3,1,0],[2,4,0],[0,0,0]])
    r=m.compute()
    assert r['mIoU']==pytest.approx((3/6+4/7)/2)
    assert r['mF1']==pytest.approx((6/9+8/11)/2)
    assert r['OA']==pytest.approx(.7)
    assert r['Kappa']==pytest.approx(.4)
    assert r['class_F1'][2] is None
    assert r['valid_pixels']==10


def test_whole_dataset_accumulation_and_ignore():
    m=metric_from_labels([0,0,1,1,255],[0,1,1,2,0])
    split=metric_from_labels([0,0],[0,1])
    second=metric_from_labels([1,1,255],[1,2,0])
    split.matrix+=second.matrix
    assert split.compute()==m.compute()
    assert m.compute()['valid_class_ids']==[0,1,2]  # false-positive-only class retained
    assert m.compute()['valid_pixels']==4


def test_runtime_evaluate_uses_global_pixel_weights():
    from rsbench_innovation.runtime import evaluate
    class FixedModel(nn.Module):
        def __init__(self):
            super().__init__();self.anchor=nn.Parameter(torch.tensor(0.))
        def forward(self,a,b):return a+self.anchor*0
    loader=[]
    for n,target_class in [(2,0),(8,1)]:
        logits=torch.zeros(1,3,1,n);logits[:,0]=1
        loader.append((logits,torch.zeros(1,1,1,n),torch.full((1,1,n),target_class),['sample']))
    result=evaluate({'classes':3},FixedModel(),loader)
    assert result['OA']==pytest.approx(.2)
    assert result['mIoU']==pytest.approx(.1)
    assert result['mF1']==pytest.approx(1/6)
    assert result['Kappa']==pytest.approx(0)


def test_undefined_kappa_is_json_null_and_empty_is_error():
    r=metric_from_labels([1,1],[1,1]).compute()
    assert r['Kappa'] is None and r['OA']==1
    assert 'NaN' not in json.dumps(r,allow_nan=False)
    with pytest.raises(ValueError): Confusion(7).compute()


def count(fn, **kwargs):
    c=Counter(**kwargs)
    with torch.inference_mode(),c:fn()
    assert not c.result()['unsupported'],c.result()['unsupported']
    return sum(c.result()['classified_partial_FLOPs'].values())


def test_conv_groups_bias_and_matmul():
    x=torch.randn(1,4,6,6);w=torch.randn(8,2,3,3);bias=torch.randn(8)
    assert count(lambda:F.conv2d(x,w,bias,groups=2))==2*8*4*4*2*3*3+8*4*4
    a,b=torch.randn(2,3),torch.randn(3,5)
    assert count(lambda:a@b)==2*2*5*3


def test_norm_activation_and_bilinear_formulas():
    x=torch.randn(2,4,3,3);weight=torch.ones(4);bias=torch.zeros(4)
    assert count(lambda:F.group_norm(x,2,weight,bias))==7*x.numel()+3*4
    assert count(lambda:F.batch_norm(x,torch.zeros(4),torch.ones(4),weight,bias,training=False))==2*x.numel()+5*4
    assert count(lambda:F.layer_norm(x,(3,3)))==5*x.numel()+3*8
    assert count(lambda:F.instance_norm(x))==5*x.numel()+3*8
    assert count(lambda:F.interpolate(x,size=(5,5),mode='bilinear',align_corners=False))==7*2*4*25+6*2*25+coordinate_work(5,5,False)
    assert count(lambda:torch.sigmoid(x))==4*x.numel()
    assert count(lambda:F.softplus(x))==2*x.numel()
    assert count(lambda:torch.rsqrt(x.abs()+1))==4*x.numel() # abs,add,sqrt,reciprocal


@pytest.mark.parametrize('power,factor',[(0,0),(1,0),(2,1),(3,2),(4,2),(-2,2),(.5,1)])
def test_integer_power(power,factor):
    x=torch.ones(5)
    assert count(lambda:x.pow(power))==5*factor


def test_complex_and_fft():
    z=torch.randn(2,4,dtype=torch.complex64)
    assert count(lambda:z*z)==6*z.numel()
    assert count(lambda:z.abs())==4*z.numel()
    assert count(lambda:torch.fft.fft(z,dim=-1))==5*z.numel()*math.log2(4)
    a,b=torch.randn(2,4,3,5),torch.randn(4,7,3)
    assert count(lambda:torch.einsum('b k d l,k c d ->b k c l',a,b))==2*2*4*7*5*3


def test_auxiliary_mse_and_all_scalar_accumulations_excluded():
    a,b=torch.randn(2,3),torch.randn(2,3)
    assert count(lambda:(F.mse_loss(a,b)*.1+F.mse_loss(b,a)*.1),exclude_auxiliary_mse=True)==0
    assert count(lambda:F.mse_loss(a,b))==3*a.numel()


def test_unknown_is_incomplete_and_not_fake_zero():
    x=torch.randn(2,3)
    c=Counter()
    with c:torch.linalg.det(x@x.t())
    r=c.result()
    assert r['unsupported_count']>0
    assert r['GFLOPs_model'] is None and r['GFLOPs_fusion'] is None


def test_scope_partition_nested_host_inside_fusion_and_hooks_cleaned():
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.encoders=nn.Linear(3,3,bias=False);self.head=nn.Linear(3,1,bias=False);self.fusion=nn.Identity()
        def forward(self,x):return self.head(self.fusion(self.encoders(x)+x))
    model=Model();c=Counter()
    with module_scopes(model,c),c:model(torch.ones(1,3))
    totals=c.result()['classified_partial_FLOPs']
    assert totals=={'encoders':18.,'fusion':3.,'head':6.,'other':0.}
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_opaque_scan_and_wavelet_formulas():
    coeff=np.ones((3,8,8),dtype=np.float32)
    assert idwt_haar_flops((coeff,(None,None,None)))==3*3*16*16
    assert idwt_haar_flops((np.zeros_like(coeff),(coeff,coeff,coeff)))==8*3*16*16
    assert idwt_haar_flops((coeff,(coeff,None,None)))==6*3*16*16
    assert idwt_haar_flops((coeff,(None,coeff,None)))==4*3*16*16
    u=torch.zeros(2,12,16);a=torch.zeros(12,3)
    assert scan_flops(u,a,True,True,True)==(8*3+1+2+2)*u.numel()


def test_fusion_only_skips_host_head_arithmetic_and_exports_only_fusion():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders=nn.Linear(3,3,bias=False)
            self.head=nn.Linear(3,1,bias=False)
            self.fusion=nn.Identity()
        def forward(self,x):return self.head(self.fusion(self.encoders(x)+x))
    model=Model();counter=Counter(count_groups={'fusion'})
    with module_scopes(model,counter),counter:model(torch.ones(1,3))
    report=counter.result()
    assert report['GFLOPs_fusion']==3/1e9
    assert report['measurement_scope']=='fusion_only'
    assert not {'GFLOPs_model','GFLOPs_by_group','classified_partial_FLOPs'} & report.keys()
    assert {r['group'] for r in report['operator_ledger']}=={'fusion'}
    assert report['classified_partial_FLOPs_fusion']==3
