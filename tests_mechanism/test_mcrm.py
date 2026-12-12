import random
import pytest
import torch
from torch import nn
from rsbench_mechanism.mcrm import MCRMSupplement
from rsbench_mechanism.model import FPN64
from rsbench_m.specialized import load_exact_component


def seeded(seed):
    random.seed(seed);torch.manual_seed(seed)


def test_mask_exact_author_parity_balanced_batch_determinism_and_input_protection():
    m=MCRMSupplement((16,32,64,128),3,FPN64,{'ratio':.75})
    a=torch.ones(8,3,20,30);b=torch.ones(8,1,20,30)
    author=load_exact_component('mobanet','apply_mcrc_mask')
    seeded(13);expected=author(a.clone(),b.clone(),ratio=.75,num_blocks=1,block_scale=(.1,.3),aspect_ratio=(.5,2.))
    seeded(13);actual=m.preprocess_inputs(a,b)
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert (actual[0]==0).flatten(1).any(1).sum()==3
    assert (actual[1]==0).flatten(1).any(1).sum()==3
    assert torch.equal(a,torch.ones_like(a)) and torch.equal(b,torch.ones_like(b))
    seeded(13);again=m.preprocess_inputs(a,b)
    for x,y in zip(actual,again):assert torch.equal(x,y)
    # Preserve source floor rule: effective batch via accumulation is not mask batch.
    small=MCRMSupplement((16,32,64,128),3,FPN64)
    with pytest.raises(ValueError,match='both modalities'):
        small.preprocess_inputs(a[:2],b[:2])
    diagnostic=MCRMSupplement((16,32,64,128),3,FPN64,{'strict_balanced_batch':False})
    assert all(torch.equal(x,y) for x,y in zip(diagnostic.preprocess_inputs(a[:2],b[:2]),(a[:2],b[:2])))


def test_hard_label_and_source_loss_exact_parity_empty_gradient():
    m=MCRMSupplement((16,32,64,128),3,FPN64)
    main=torch.zeros(2,3,4,5);main[:,1]=2
    target=torch.ones(2,4,5,dtype=torch.long);target[0,0,0]=2;target[1,0,0]=255
    hard=target.clone();hard[main.argmax(1)==target]=255
    assert torch.equal(m.hard_labels(main,target),hard)
    a=torch.randn_like(main,requires_grad=True);b=torch.randn_like(main,requires_grad=True)
    m._aux_logits=(a,b)
    criterion=load_exact_component('mobanet','CrossEntropy2d_ignore')()
    expected=.01*(criterion(a,hard)+criterion(b,hard))
    torch.testing.assert_close(m.loss(main,target),expected)
    allcorrect=torch.ones_like(target)
    zero=m.loss(main,allcorrect)
    assert zero==0 and torch.isfinite(zero)
    zero.backward()
    assert a.grad is not None and torch.equal(a.grad,torch.zeros_like(a.grad))
    assert b.grad is not None and torch.equal(b.grad,torch.zeros_like(b.grad))


def test_common_fpn_heads_training_only_and_modal_gradients():
    torch.set_num_threads(2)
    widths=(16,32,64,128)
    m=MCRMSupplement(widths,3,FPN64)
    a=[torch.randn(2,c,8//2**s,8//2**s,requires_grad=True) for s,c in enumerate(widths)]
    b=[torch.randn_like(x,requires_grad=True) for x in a]
    calls=[]
    handles=[head.register_forward_hook(lambda m,i,o:calls.append(m)) for head in (m.opt_head,m.sar_head)]
    m.cache_auxiliary(a,b,(32,32))
    assert len(calls)==2
    main=torch.randn(2,3,32,32,requires_grad=True);target=torch.randint(0,3,(2,32,32))
    loss=m.loss(main,target);loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in a+b)
    assert any(p.grad is not None for p in m.opt_head.parameters())
    m.eval();m.cache_auxiliary(a,b,(32,32))
    assert len(calls)==2 and m._aux_logits is None
    assert m.loss(main,target)==0
    x=torch.randn(2,3,8,8);y=torch.randn(2,1,8,8)
    xx,yy=m.preprocess_inputs(x,y)
    assert xx is x and yy is y
    for handle in handles:handle.remove()


def test_missing_aux_or_unknown_options_fail_closed():
    m=MCRMSupplement((16,32,64,128),3,FPN64)
    with pytest.raises(RuntimeError,match='cached'):
        m.loss(torch.randn(2,3,4,4),torch.zeros(2,4,4,dtype=torch.long))
    with pytest.raises(ValueError,match='Unknown'):
        MCRMSupplement((16,32,64,128),3,FPN64,{'imaginary':True})
