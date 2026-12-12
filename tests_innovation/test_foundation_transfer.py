import copy,gc
from pathlib import Path
import pytest,torch,yaml
from torch import nn
from torch.nn import functional as F
from rsbench_innovation.model import build,validate_config
from rsbench_innovation.protocol import comparison_signature
from rsbench_innovation.foundation import MMAdapterBridge,m2_source
from rsbench_innovation.special import moba_source
from rsbench_innovation.flops_ops import Counter

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/innovation/resnet18/whu/full'
METHODS=('mfnet_r18_fpn64','mobanet_r18_fpn64','m2dino_r18_fpn64')
torch.set_num_threads(2)

def cfg(method,small=False):
    c=yaml.safe_load((CONFIG/f'{method}_seed100.yaml').read_text())
    if small:
        c.update(purpose='graph_check',backbone_checkpoint=None,train_crop=64,eval_tile_size=64)
        c.pop('experiment_cohort')
        c['mechanism']={'image_size':64,**({'mcrm_ratio':.25} if method.startswith('moba') else {})}
    return c


def test_shared_whu_recipe_matches_ref_mca_whf():
    references=[cfg(m) for m in ('refnet_r18_fpn64','mcanet_r18_fpn64','whfnet_r18_fpn64')]
    common=('dataset','classes','opt_channels','sar_channels','seed','init_seed','epochs','workers','amp','lr','weight_decay','grad_clip','train_crop',
            'manifests','label_map','normalization','backbone_checkpoint','microbatch','accumulation_steps','effective_batch_size',
            'eval_batch_size','eval_mode','eval_tile_size','optimizer','scheduler','data_fingerprint_sha256')
    signature=comparison_signature(references[0])
    for method in METHODS:
        c=cfg(method);validate_config(c)
        assert c['seed']==100 and c['microbatch']==16 and c['accumulation_steps']==1
        assert comparison_signature(c)==signature
        for reference in references:
            assert {k:c[k] for k in common}=={k:reference[k] for k in common}
    assert cfg('mobanet_r18_fpn64')['mechanism']['mcrm_ratio']==.25


def test_mf_lambda_exchange_is_simultaneous_and_uses_both_modalities():
    class Constant(nn.Module):
        def __init__(self,value):super().__init__();self.value=value
        def forward(self,x):return torch.ones_like(x)*self.value
    m=MMAdapterBridge(4)
    m.Img_Adapter=m.DSM_Adapter=m.norm2=nn.Identity()
    m.MLPx_Adapter=Constant(2);m.MLPy_Adapter=Constant(3)
    with torch.no_grad():m.wx_Adapter.fill_(.2);m.wy_Adapter.fill_(.7)
    x,y=m(torch.zeros(2,4,3,3),torch.zeros(2,4,3,3))
    torch.testing.assert_close(x,torch.full_like(x,2.8))
    torch.testing.assert_close(y,torch.full_like(y,2.7))
    (x.sum()+y.sum()).backward()
    assert m.wx_Adapter.grad is not None and m.wy_Adapter.grad is not None


def test_mf_cross_feedback_reaches_later_optical_host_blocks():
    model=build(cfg('mfnet_r18_fpn64',True)).eval()
    received=[]
    h=model.encoders.opt.stages[1][0].register_forward_pre_hook(lambda m,a:received.append(a[0].detach().clone()))
    a=torch.randn(2,3,64,64);b=torch.randn(2,1,64,64)
    with torch.inference_mode():
        model(a,b);model(a,torch.flip(b,(-1,)))
    h.remove()
    assert len(received)==2 and not torch.allclose(received[0],received[1])


def test_mf_learned_dfm_has_two_native_pyramids_and_transpose_cost_is_counted():
    model=build(cfg('mfnet_r18_fpn64',True))
    assert model.fusion.pyramid_opt[0][1].__class__.__name__=='Norm2d'
    assert isinstance(model.fusion.pyramid_opt[0][1].ln,nn.LayerNorm)
    assert isinstance(model.fusion.pyramid_sar[0][1],nn.BatchNorm2d)
    assert sum(isinstance(m,nn.ConvTranspose2d) for m in model.fusion.modules())==6
    x=torch.randn(1,3,2,2);weight=torch.randn(3,5,2,2);bias=torch.randn(5)
    counter=Counter(count_groups={'fusion'})
    with torch.inference_mode(),counter:y=F.conv_transpose2d(x,weight,bias,stride=2)
    report=counter.result()
    assert report['unsupported_count']==0
    assert report['classified_partial_FLOPs_fusion']==2*x.numel()*5*2*2+y.numel()


def test_m2_all_dense_experts_and_six_adapters_execute_with_two_glms_and_tasc():
    model=build(cfg('m2dino_r18_fpn64',True)).eval()
    calls={k:0 for k in ('opt','aux','spatial','CSDF','GLM','TASC')}
    handles=[]
    def count(name):
        def hook(*args):calls[name]+=1
        return hook
    for adapter in model.fusion.hm3e:
        for name,module in [('opt',adapter.expert_opt),('aux',adapter.expert_aux),('spatial',adapter.expert_spatial[1]),('CSDF',adapter.csdf_fusion)]:
            handles.append(module.register_forward_hook(count(name)))
    for module in (model.fusion.gated_lat_17,model.fusion.gated_lat_11):handles.append(module.register_forward_hook(count('GLM')))
    handles.append(model.fusion.shallow_gate.register_forward_hook(count('TASC')))
    with torch.inference_mode():model(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    for handle in handles:handle.remove()
    assert calls=={'opt':6,'aux':6,'spatial':6,'CSDF':6,'GLM':2,'TASC':1}
    for adapter in model.fusion.hm3e:
        weights=adapter.router(torch.randn(2,7,adapter.router.gate[0].in_features))
        assert (weights>0).all()
        torch.testing.assert_close(weights.sum(-1),torch.ones(2,7))


def test_m2_auxiliary_tokens_affect_hm3e_and_receive_gradients_after_zero_init():
    adapter=m2_source().HM3EAdapter(32,rank=8).eval()
    with torch.no_grad():
        for expert in (adapter.expert_opt,adapter.expert_aux,adapter.expert_spatial):expert[-1].weight.normal_(std=.1)
    optical=torch.randn(2,16,32,requires_grad=True)
    auxiliary=torch.randn(2,16,32,requires_grad=True)
    result=adapter(optical,4,4,auxiliary)
    assert not torch.allclose(result,adapter(optical,4,4,torch.zeros_like(auxiliary)))
    result.square().mean().backward()
    assert auxiliary.grad is not None and auxiliary.grad.abs().sum()>0
    assert adapter.router.gate[-1].weight.grad.abs().sum()>0


def test_moba_masking_batch16_is_balanced_and_single_modality_only():
    src=moba_source()
    a,b=src.apply_mcrc_mask(torch.ones(16,3,64,64),torch.ones(16,1,64,64),ratio=.25,
        num_blocks=1,block_scale=(.1,.3),aspect_ratio=(.5,2.))
    left=(a==0).flatten(1).any(1);right=(b==0).flatten(1).any(1)
    assert int(left.sum())==int(right.sum())==2
    assert not (left&right).any() and int((~left&~right).sum())==12


@pytest.mark.parametrize('method',METHODS)
def test_common_output_and_valid_gradients(method):
    m=build(cfg(method,True)).train()
    n=16 if method.startswith('moba') else 2
    a,b=torch.randn(n,3,64,64),torch.randn(n,1,64,64)
    target=torch.randint(0,7,(n,64,64));target[:,0,0]=255
    inputs=(a.clone(),b.clone());features=[];head_calls=[]
    def record(module,args):
        features.append([tuple(x.shape) for x in args[0]])
        head_calls.append(1)
    h=m.head.register_forward_pre_hook(record)
    y=m(a,b);loss=m.loss_from_logits(y,target);loss.backward()
    assert tuple(y.shape)==(n,7,64,64) and torch.isfinite(loss)
    assert [shape[1:] for shape in features[0]]==[(64,16,16),(128,8,8),(256,4,4),(512,2,2)]
    assert len(head_calls)==(3 if method.startswith('moba') else 1)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    torch.testing.assert_close(a,inputs[0]);torch.testing.assert_close(b,inputs[1])
    if not method.startswith('moba'):
        torch.testing.assert_close(loss,F.cross_entropy(y.float(),target,ignore_index=255))
    head_calls.clear();m.eval()
    with torch.inference_mode():out=m(a,b)
    assert tuple(out.shape)==tuple(y.shape) and len(head_calls)==1 and m.fusion.training_auxiliaries=={}
    h.remove();del m;gc.collect()


def test_mf_id_rejects_unimplemented_alternative_variant():
    c=cfg('mfnet_r18_fpn64');c['fusion_variant']='MMLoRA'
    with pytest.raises(ValueError,match='MMAdapter'):validate_config(c)
