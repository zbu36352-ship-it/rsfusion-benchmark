import copy
import pytest
import torch
from torch import nn
from rsbench_mechanism.model import build, BaselineSchedule
from rsbench_mechanism.backbone import HostEncoder, EncoderPair, bchw, state_hash
from rsbench_mechanism.catalog import validate_config, comparison_signature


def cfg(method='mean', backbone='swin_t', **kw):
    return dict(method=method,backbone=backbone,classes=6,purpose='graph_check',seed=2026,**kw)


@pytest.mark.parametrize('name',['swin_t','resnet18'])
def test_unadapted_interleaved_host_matches_native_layers(name):
    torch.set_num_threads(2)
    model=build(cfg(backbone=name)).eval()
    optical=torch.randn(2,3,64,64);sar=torch.randn(2,1,64,64)
    with torch.no_grad():
        actual=model.encoders(optical,sar,model.schedule)
        features=[]
        a,b=model.encoders.opt.stem(optical),model.encoders.sar.stem(sar)
        for s in range(4):
            a=model.encoders.opt.stages[s](a);b=model.encoders.sar.stages[s](b)
            features.append((bchw(a)+bchw(b))/2 if name=='swin_t' else (a+b)/2)
            if name=='swin_t' and s<3:
                a=model.encoders.opt.downsamples[s](a);b=model.encoders.sar.downsamples[s](b)
    for x,y in zip(actual,features): torch.testing.assert_close(x,y,rtol=0,atol=0)


@pytest.mark.parametrize('name',['swin_t','resnet18'])
def test_stem_sum_equals_repeated_standardized_sar(name):
    torch.set_num_threads(2)
    optical=HostEncoder(name,3,2026,diagnostic=True).eval()
    sar=HostEncoder(name,1,2026,diagnostic=True).eval()
    x=torch.randn(2,1,32,32)
    torch.testing.assert_close(optical.stem(x.repeat(1,3,1,1)),sar.stem(x),rtol=1e-4,atol=2e-6)


def test_bone_head_and_global_rng_independent_of_fusion_construction():
    torch.set_num_threads(2)
    torch.manual_seed(87);before=torch.get_rng_state().clone()
    mean=build(cfg());concat=build(cfg('concat'));cmx=build(cfg('cmx'))
    assert torch.equal(before,torch.get_rng_state())
    assert mean.initial_hashes==concat.initial_hashes==cmx.initial_hashes
    assert state_hash(mean.head)==state_hash(concat.head)==state_hash(cmx.head)
    assert mean.encoders.opt.stages[0][0].attn.qkv.weight.data_ptr()!=mean.encoders.sar.stages[0][0].attn.qkv.weight.data_ptr()


def test_common_full_and_frozen_training_masks():
    torch.set_num_threads(2)
    model=build(cfg('cmx',training_group='frozen'));model.train()
    assert all(not p.requires_grad for p in model.encoders.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    assert model.schedule.training and not model.encoders.training


def test_no_raw_native_name_or_task_or_recipe_silence():
    with pytest.raises(ValueError):validate_config(cfg('mft_query'))
    with pytest.raises(ValueError):validate_config(cfg('mf_mmlora',backbone='resnet18'))
    with pytest.raises(ValueError):build(cfg(feedback=False))
    with pytest.raises(ValueError):build(dict(method='mean',classes=6,purpose='benchmark'))
    with pytest.raises(ValueError):build(cfg('pad_reg'))


def test_mft_patch_is_real_cls_and_dense_rejected():
    torch.set_num_threads(2)
    model=build(cfg('mft_query',task='patch_classification',label_scope='patch_center'))
    output=model(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    assert output.shape==(2,6)
    output.square().mean().backward()
    assert model.schedule.token_wA.grad is not None
    assert model.identity['adaptation']['dense_eligible'] is False


def test_comparison_signature_excludes_method_seed_but_separates_loss_and_training():
    a=cfg('cmx',training_group='full',loss_group='structure_ce')
    b=dict(a,method='asanet',seed=2027)
    assert comparison_signature(a)==comparison_signature(b)
    assert comparison_signature(a)!=comparison_signature(dict(a,training_group='frozen'))
    assert comparison_signature(a)!=comparison_signature(dict(a,loss_group='mechanism_regularized'))


def test_all_ignored_loss_has_finite_zero_and_gradient():
    torch.set_num_threads(2)
    model=build(cfg('mean',backbone='resnet18'))
    logits=model(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    loss=model.loss_from_logits(logits,torch.full((2,64,64),255,dtype=torch.long))
    assert loss==0 and torch.isfinite(loss)
    loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA RNG state check')
def test_cpu_constructor_preserves_cuda_rng():
    torch.cuda.manual_seed_all(655);before=torch.cuda.get_rng_state().clone()
    build(cfg('cmx'))
    assert torch.equal(before,torch.cuda.get_rng_state())


@pytest.mark.parametrize('method,extra', [('mean',{'feedback':True}),('mf_mmlora',{'tasc_forward':True})])
def test_ignored_mechanism_keys_are_rejected(method,extra):
    with pytest.raises(ValueError,match='Unknown/ignored'):
        validate_config(cfg(method,mechanism=extra))
