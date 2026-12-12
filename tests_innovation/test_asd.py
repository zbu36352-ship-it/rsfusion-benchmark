import copy
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F
import yaml
from rsbench_innovation.asd import author_core,ASDInnovation
from rsbench_innovation.model import build,validate_config
from rsbench_innovation.flops_ops import Counter
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def test_sacm_retained_forward_and_all_gradients_match_raw_author():
    torch.manual_seed(100);native=author_core().SACM(16,4).double()
    from rsbench_innovation.asd import ASDInnovation
    cfg={'image_size':128};adapt=ASDInnovation(7,cfg).fusions[-1].double()
    # Same width and kernel; remove only author-declared but unused gammas.
    del native.gama1;del native.gama2
    a=torch.randn(2,512,4,4,dtype=torch.double) # check fixed shape below using separate native width
    native=author_core().SACM(512,4).double();del native.gama1;del native.gama2
    adapt.load_state_dict(native.state_dict(),strict=True)
    a.requires_grad_();b=torch.randn_like(a,requires_grad=True)
    ya,yb=adapt(a,b),native(a,b);torch.testing.assert_close(ya,yb)
    args=(a,b,*adapt.parameters());ga=torch.autograd.grad(ya.square().mean(),args)
    gb=torch.autograd.grad(yb.square().mean(),(a,b,*native.parameters()))
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y)


def test_sda_independent_three_gaussian_formula_and_gradients():
    source=torch.randn(3,4,2,2,requires_grad=True);target=torch.randn(3,4,2,2,requires_grad=True)
    m=ASDInnovation(7,{'image_size':64});actual=m.sda(source,target)
    v=torch.cat([source.flatten(1),target.flatten(1)],0)
    # Independent pair loop; detached adaptive bandwidth and biased full Gram blocks.
    distance=torch.stack([torch.stack([((x-y)**2).sum() for y in v]) for x in v])
    bandwidth=distance.detach().sum()/30/2
    kernel=sum(torch.exp(-distance/(bandwidth*2**i)) for i in range(3))
    expected=kernel[:3,:3].mean()+kernel[3:,3:].mean()-kernel[:3,3:].mean()-kernel[3:,:3].mean()
    torch.testing.assert_close(actual,expected)
    ga=torch.autograd.grad(actual,(source,target),retain_graph=True);gb=torch.autograd.grad(expected,(source,target))
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    x=torch.zeros(2,4,2,2,requires_grad=True);loss=m.sda(x,x);loss.backward()
    assert loss==0 and torch.isfinite(x.grad).all()


@pytest.mark.parametrize('dataset',['whu','potsdam'])
def test_recipes_use_exact_registered_common_conditions(dataset):
    d=ROOT/f'configs/innovation/resnet18/{dataset}/full';base=yaml.safe_load((d/'concat_r18_fpn64_seed100.yaml').read_text())
    for name in ('asd',):
        cfg=yaml.safe_load((d/f'{name}_r18_fpn64_seed100.yaml').read_text());validate_config(cfg)
        for k,v in base.items():
            if k not in {'method','recipe_status','adaptation_status'}:assert cfg[k]==v
        bad=copy.deepcopy(cfg);bad.pop('fusion_variant')
        with pytest.raises(ValueError):validate_config(bad)


def test_asd_five_paths_loss_only_train_and_host_output_shapes():
    cfg=yaml.safe_load((ROOT/'configs/innovation/resnet18/whu/full/asd_r18_fpn64_seed100.yaml').read_text())
    cfg.update(purpose='graph_check',backbone_checkpoint=None,train_crop=64,eval_tile_size=64,experiment_cohort='DIAGNOSTIC_ONLY');cfg['mechanism']={'image_size':64}
    model=build(cfg);seen=[]
    for m in model.fusion.fusions:m.register_forward_hook(lambda *args:seen.append(True))
    y=model(torch.randn(2,3,64,64),torch.randn(2,1,64,64));assert y.shape==(2,7,64,64) and len(seen)==5
    assert set(model.fusion.regularizers)=={'semantic_distribution_alignment'}
    model.loss_from_logits(y,torch.zeros(2,64,64,dtype=torch.long)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    model.eval()
    with torch.inference_mode():model(torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert not model.fusion.regularizers


def test_hard_activations_have_explicit_nonzero_reference_cost():
    x=torch.randn(2,8)
    for fn,scale in [(F.hardsigmoid,2),(F.hardswish,3)]:
        counter=Counter()
        with counter:fn(x)
        result=counter.result();assert result['unsupported_count']==0
        assert sum(result['classified_partial_FLOPs'].values())==scale*x.numel()
