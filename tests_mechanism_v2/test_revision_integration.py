import copy
import pytest
import torch
from torch.nn import functional as F
from rsbench_mechanism_v2.model import build
from rsbench_mechanism_v2.catalog import IMPLEMENTATION_VERSION, validate_config


def config(method,backbone='resnet18',**kw):
    return dict(method=method,backbone=backbone,classes=6,purpose='graph_check',seed=2026,**kw)


@pytest.mark.parametrize('backbone',['swin_t','resnet18'])
def test_normalized_PAD_stream_really_reaches_next_host_stage(backbone):
    torch.set_num_threads(2)
    m=build(config('pad_struct',backbone)).eval()
    recorded={}
    # Hook the actual host boundary, independently of schedule.after_stage.
    h1=m.schedule.norm_opt[0].register_forward_pre_hook(lambda module,args:recorded.update(raw=args[0].detach().clone()))
    next_module=m.encoders.opt.downsamples[0] if backbone=='swin_t' else m.encoders.opt.stages[1]
    h2=next_module.register_forward_pre_hook(lambda module,args:recorded.update(next=args[0].detach().clone()))
    with torch.no_grad():m(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    h1.remove();h2.remove()
    raw=recorded['raw'].permute(0,2,3,1)
    expected=F.layer_norm(raw,(raw.shape[-1],),eps=1e-6)
    if backbone=='resnet18':expected=expected.permute(0,3,1,2)
    torch.testing.assert_close(recorded['next'],expected,rtol=1e-5,atol=1e-6)
    original=raw if backbone=='swin_t' else recorded['raw']
    assert not torch.allclose(recorded['next'],original)


def test_pad_pair_has_identical_logits_and_only_source_regularizer_changes_loss():
    torch.set_num_threads(2)
    a=build(config('pad_struct')).eval()
    b=build(config('pad_reg',loss_group='mechanism_regularized')).eval()
    assert a.identity['initial_backbone_hashes']==b.identity['initial_backbone_hashes']
    for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    x,y=torch.randn(2,3,64,64),torch.randn(2,1,64,64)
    target=torch.randint(0,6,(2,64,64))
    za,zb=a(x,y),b(x,y)
    torch.testing.assert_close(za,zb,rtol=0,atol=0)
    ce=F.cross_entropy(zb,target)
    expected=sum(module.penalty_loss for module in b.schedule.fuse)
    torch.testing.assert_close(b.loss_from_logits(zb,target),ce+expected)
    torch.testing.assert_close(a.loss_from_logits(za,target),ce)
    counts=b.identity['parameter_counts']
    assert counts['total']==sum(p.numel() for p in b.parameters())


def test_version_guard_cannot_silently_reuse_V1_benchmark_config():
    cfg=config('mean');cfg.update(purpose='benchmark',backbone_checkpoint={'path':'unused','sha256':'0'*64})
    with pytest.raises(ValueError,match='V1'):validate_config(cfg)
    cfg['implementation_version']=IMPLEMENTATION_VERSION
    validate_config(cfg)
