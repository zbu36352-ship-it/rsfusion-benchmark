"""Independent sparse-label objective review, with direct PyTorch references."""
import copy
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_faithful_v2.model import FaithfulModel
from rsbench_faithful_v2.runtime import train_epoch


torch.set_num_threads(2)


class _ObjectiveToy(nn.Module):
    _targets=FaithfulModel._targets
    objective_denominators=FaithfulModel.objective_denominators
    loss_components=FaithfulModel.loss_components
    loss_from_logits=FaithfulModel.loss_from_logits

    def __init__(self,weights=(.2,.3),side=False,pad=False):
        super().__init__()
        self.method='pad_full_r18' if pad else 'esanet_full_r18'
        self.conv=nn.Conv2d(3,2,1)
        self.register_buffer('class_weights',torch.tensor(weights))
        self.fusion=nn.Module()
        self.fusion.auxiliary_weights={'side2':.4} if side else {}
        self.fusion.auxiliary_target_rates={'side2':2} if side else {}
        self.fusion.auxiliary_logits={}
        self.fusion.regularizers={}
        self.aux_loss=torch.tensor(0.)

    def forward(self,a,b):
        y=self.conv(a)
        self.fusion.auxiliary_logits={'side2':F.avg_pool2d(y,2)} if self.fusion.auxiliary_weights else {}
        if self.method=='pad_full_r18':
            # Four already-.1-weighted mean penalties, one per stage.
            self.fusion.regularizers={f'amplitude_stage{i}':.1*(i+1)*a.square().mean()*self.conv.weight.square().mean()
                                      for i in range(4)}
            self.aux_loss=sum(self.fusion.regularizers.values())
        return y


def test_fractional_weighted_ce_denominator_must_not_be_floored_to_one():
    model=_ObjectiveToy().train()
    a,b=torch.randn(1,3,2,2),torch.randn(1,1,2,2)
    target=torch.tensor([[[255,255],[255,1]]])
    logits=model(a,b)
    actual=model.loss_from_logits(logits,target)
    expected=F.cross_entropy(logits,target,weight=model.class_weights,ignore_index=255)
    assert 0<model.objective_denominators(target)['main']<1
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    actual_grad=torch.autograd.grad(actual,model.conv.parameters(),retain_graph=True)
    expected_grad=torch.autograd.grad(expected,model.conv.parameters())
    for x,y in zip(actual_grad,expected_grad):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)


def test_accumulation_sparse_fractional_weight_mass_matches_direct_full_window_ce():
    torch.manual_seed(912)
    model=_ObjectiveToy().train();reference=copy.deepcopy(model)
    a,b=torch.randn(3,3,2,2),torch.randn(3,1,2,2)
    target=torch.full((3,2,2),255,dtype=torch.long);target[0,1,1]=1
    optimizer=torch.optim.SGD(model.parameters(),lr=.08)
    opt_reference=torch.optim.SGD(reference.parameters(),lr=.08)
    stats=train_epoch({'accumulation_steps':8,'grad_clip':None,'amp':False,'classes':2},model,
            [(a[:1],b[:1],target[:1],['0']),(a[1:],b[1:],target[1:],['1','2'])],optimizer)
    expected=F.cross_entropy(reference(a,b),target,weight=reference.class_weights,ignore_index=255)
    expected.backward();opt_reference.step()
    assert stats['optimizer_steps']==1
    for x,y in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)
    assert stats['CE']==pytest.approx(float(expected.detach()),rel=1e-6)


def test_multiscale_aux_zero_valid_targets_does_not_contaminate_main_gradients():
    model=_ObjectiveToy(weights=(1.,4.),side=True).train()
    a,b=torch.randn(2,3,4,4),torch.randn(2,1,4,4)
    target=torch.full((2,4,4),255,dtype=torch.long)
    target[:,1::2,1::2]=1
    logits=model(a,b);parts=model.loss_components(logits,target)
    assert parts['side2'][1]==0 and parts['side2'][2]==.4
    assert parts['side2'][0]==0
    expected=F.cross_entropy(logits,target,weight=model.class_weights,ignore_index=255)
    actual=model.loss_from_logits(logits,target)
    torch.testing.assert_close(actual,expected)
    actual.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_all_ignore_supervision_remains_finite_differentiable_zero():
    model=_ObjectiveToy(side=True).train()
    a,b=torch.randn(2,3,4,4),torch.randn(2,1,4,4)
    target=torch.full((2,4,4),255,dtype=torch.long)
    loss=model.loss_from_logits(model(a,b),target)
    assert torch.isfinite(loss) and loss==0
    loss.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad)==0 for p in model.parameters())


def test_pad_sample_mean_penalty_and_aux_pointfour_are_added_exactly_once_under_accumulation():
    torch.manual_seed(15)
    model=_ObjectiveToy(side=True,pad=True).train();reference=copy.deepcopy(model)
    a,b=torch.randn(3,3,4,4),torch.randn(3,1,4,4)
    target=torch.randint(2,(3,4,4));target[0,:2]=255;target[1,:,0]=255
    opt=torch.optim.SGD(model.parameters(),lr=.02);opt_reference=torch.optim.SGD(reference.parameters(),lr=.02)
    train_epoch({'accumulation_steps':8,'grad_clip':None,'amp':False,'classes':2},model,
               [(a[:1],b[:1],target[:1],['0']),(a[1:],b[1:],target[1:],['1','2'])],opt)
    logits=reference(a,b)
    coarse_target=F.interpolate(target[:,None].float(),size=(2,2),mode='nearest')[:,0].long()
    expected=F.cross_entropy(logits,target,ignore_index=255)+.4*F.cross_entropy(reference.fusion.auxiliary_logits['side2'],coarse_target,ignore_index=255)
    expected=expected+sum(reference.fusion.regularizers.values())
    expected.backward();opt_reference.step()
    for x,y in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)


def test_new_v2_source_lock_covers_all_new_heads_sources_without_changing_v1_identity():
    from rsbench_faithful_v2.runtime import source_lock
    lock=source_lock()
    for name in ('heads.py','vendor_heads/uper_head.py','vendor_heads/fcn_head.py','vendor_heads/psp_head.py','vendor_heads/decode_head.py','vendor_heads/source_manifest.json'):
        assert 'rsbench_faithful_v2/'+name in lock['files']
    assert 'tools/faithful_v2_benchmark.py' in lock['files']
