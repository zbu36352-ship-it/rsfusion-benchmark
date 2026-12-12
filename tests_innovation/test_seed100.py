from pathlib import Path
import copy
import pytest,torch,yaml
from rsbench_innovation.model import build,validate_config,METHODS,BASELINES
from rsbench_innovation.protocol import comparison_signature
from rsbench.model import FPNHead
from rsbench_mechanism.backbone import state_hash
ROOT=Path(__file__).resolve().parents[1]
CONFIGS=ROOT/'configs/innovation/resnet18/pie/full'
def load(method):return yaml.safe_load((CONFIGS/f'{method}_seed100.yaml').read_text())

def test_seed100_eleven_configs_share_common_recipe_and_single_seed():
    cfgs=[yaml.safe_load(p.read_text()) for p in sorted(CONFIGS.glob('*_seed100.yaml'))]
    assert len(cfgs)==11
    ignore={'method','mechanism','adaptation_status','fusion_objective_variant'}
    common=lambda c:{k:v for k,v in c.items() if k not in ignore}
    for cfg in cfgs:
        validate_config(cfg)
        assert cfg['seed']==cfg['init_seed']==100 and cfg['epochs']==100
        assert cfg['head']=='fpn64' and cfg['microbatch']==2 and cfg['accumulation_steps']==8
        assert common(cfg)==common(cfgs[0])
    assert len({comparison_signature(c) for c in cfgs})==1

@pytest.mark.parametrize('badseed',[101,-1,True,None])
def test_seed100_does_not_remove_seed_validation(badseed):
    cfg=load('cmx_r18_fpn64');cfg['seed']=badseed
    with pytest.raises(ValueError):validate_config(cfg)

def test_seed100_concat_baseline_common_host_head_and_gradients():
    torch.set_num_threads(2)
    cfg=load('concat_r18_fpn64')
    cfg.update(purpose='graph_check',backbone_checkpoint=None,mechanism={'image_size':64},train_crop=64)
    model=build(cfg)
    other=copy.deepcopy(cfg);other['method']='cmx_r18_fpn64'
    cmx=build(other)
    assert state_hash(model.head)==state_hash(cmx.head)
    assert model.encoders.initial_hashes==cmx.encoders.initial_hashes
    with torch.random.fork_rng():
        torch.manual_seed(102);reference=FPNHead(6,64)
    assert state_hash(model.head)==state_hash(reference)
    calls=[]
    hooks=[stage.register_forward_hook(lambda *args:calls.append(1)) for host in (model.encoders.opt,model.encoders.sar) for stage in host.stages]
    output=model(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
    assert output.shape==(2,6,64,64) and len(calls)==8
    loss=model.loss_from_logits(output,torch.zeros(2,64,64,dtype=torch.long));loss.backward()
    assert model.aux_loss.item()==0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(model.fusion.project)==4
    for hook in hooks:hook.remove()

