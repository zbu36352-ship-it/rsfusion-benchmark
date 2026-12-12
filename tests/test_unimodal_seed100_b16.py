import copy
import json
from pathlib import Path
import pytest
import torch
from torch.utils.data import DataLoader
from tools.unimodal_benchmark import configs, verify_rgb_equivalence
from rsbench.data import PairedDataset
from rsbench_unimodal.data import SingleModalDataset
from rsbench_unimodal.model import build, validate_config
from rsbench_unimodal.adapter import install

torch.set_num_threads(2)

@pytest.mark.parametrize('name',list(configs()))
def test_selected_modality_matches_common_loader_and_no_cross_modal_path(name):
    cfg=configs()[name]
    runtime=install()
    dataset=SingleModalDataset(cfg['manifests']['train'],cfg,True)
    paired=PairedDataset(cfg['manifests']['train'],cfg,True)
    seed=runtime.EpochDataset(dataset,100)
    expected=runtime.EpochDataset(paired,100)
    a,b,target,identifier=seed[0]
    ea,eb,et,ei=expected[0]
    assert identifier==ei
    torch.testing.assert_close(target,et)
    torch.testing.assert_close(a if cfg['input_modality']=='rgb' else b,ea if cfg['input_modality']=='rgb' else eb)
    # Read neither the inactive input nor its contents during sample loading.
    key='sar' if cfg['input_modality']=='rgb' else 'opt'
    dataset.rows[0][key]='/nonexistent/inactive-modality.tif'
    za,zb,zt,zi=seed[0]
    torch.testing.assert_close(a,za)
    torch.testing.assert_close(b,zb)
    model=build(cfg).eval()
    left=torch.stack([a,a]).requires_grad_()
    right=torch.stack([b,b]).requires_grad_()
    target=torch.stack([target,target])
    logits=model(left,right)
    inactive=right if cfg['input_modality']=='rgb' else left
    # Inactive compatibility slots may even be NaN without influencing outputs.
    with torch.no_grad():
        changed=model(left,torch.full_like(right,float('nan'))) if key=='sar' else model(torch.full_like(left,float('nan')),right)
        torch.testing.assert_close(logits,changed)
    loss=model.loss_from_logits(logits,target)
    assert torch.isfinite(loss)
    loss.backward()
    assert inactive.grad is None
    active=left if cfg['input_modality']=='rgb' else right
    assert active.grad is not None and torch.isfinite(active.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert not hasattr(model,'encoders') and not hasattr(model,'fusion')
    assert list(model.parameter_breakdown())==['backbone','common_fpn64']


def test_common_recipe_and_shared_potsdam_rgb():
    from rsbench_unimodal.model import RECIPE
    r=Path(__file__).resolve().parents[1]
    running=json.loads((r/'runs/whu_capacity15_seed100_101_102_b16/full/affnet_seed101/config.json').read_text())
    exceptions={'seed','init_seed','batch_size','loss_group'}
    for cfg in configs().values():
        validate_config(cfg)
        for key in RECIPE.keys()-exceptions:
            assert cfg[key]==running[key],key
        wrong=copy.deepcopy(cfg);wrong['microbatch']=8
        with pytest.raises(ValueError):validate_config(wrong)
    report=verify_rgb_equivalence()
    assert report['counts']=={'train':2736,'val':576,'test':2016}
    assert report['reusable_rgb_baseline']


def test_actual_batch16_optimizer_step_uses_common_runtime():
    runtime=install()
    cfg=configs()['whu_rgb']
    model=build(cfg)
    # One real local B16 batch, no persistent run or benchmark training.
    ds=runtime.EpochDataset(SingleModalDataset(cfg['manifests']['train'],cfg,True),100)
    batch=next(iter(DataLoader(ds,batch_size=16,num_workers=0)))
    assert batch[0].shape==(16,3,256,256)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    old=model.head.predict.weight.detach().clone() if hasattr(model.head,'predict') else next(model.head.parameters()).detach().clone()
    stats=runtime.train_epoch(cfg,model,[batch],optimizer)
    assert stats['optimizer_steps']==1
    current=model.head.predict.weight.detach() if hasattr(model.head,'predict') else next(model.head.parameters()).detach()
    assert not torch.equal(old,current)


def test_fusion_cost_is_zero_for_single_encoder():
    install()
    from rsbench_innovation.flops import count_model,require_complete
    cfg=configs()['whu_sar']
    model=build(cfg)
    report=require_complete(count_model(model,torch.zeros(1,3,256,256),torch.zeros(1,1,256,256)))
    assert report['GFLOPs_fusion']==0
    assert report['unsupported_count']==0


def test_explicit_skip_pilot_and_no_pilot_launch(tmp_path):
    from tools.unimodal_benchmark import skip_pilot_config,train_one
    runtime=install()
    cfg=skip_pilot_config(configs()['whu_rgb'])
    assert runtime._prepare_training(cfg,pilot=False,skip_pilot=True)==100
    with pytest.raises(ValueError):runtime._prepare_training(cfg,pilot=True,skip_pilot=True)
    with pytest.raises(ValueError):runtime._prepare_training(configs()['whu_rgb'],pilot=False,skip_pilot=True)
    from unittest.mock import patch
    with patch.object(runtime,'train',return_value={'status':'COMPLETED'}) as train:
        train_one(runtime,'whu_rgb',cfg,tmp_path,torch.device('cpu'),False,True)
        assert train.call_count==1
        assert train.call_args.kwargs=={'skip_pilot':True}
        assert train.call_args.args[2]==tmp_path/'whu_rgb/full'
        assert not (tmp_path/'whu_rgb/pilot').exists()


def test_prior_queue_must_complete_successfully(tmp_path):
    from tools.unimodal_benchmark import require_completed_queue
    with pytest.raises(RuntimeError):require_completed_queue(tmp_path)
    for status in ('RUNNING','FAILED'):
        (tmp_path/'progress.json').write_text(json.dumps({'status':status}))
        with pytest.raises(RuntimeError):require_completed_queue(tmp_path)
    (tmp_path/'progress.json').write_text(json.dumps({'status':'COMPLETED'}))
    require_completed_queue(tmp_path)
