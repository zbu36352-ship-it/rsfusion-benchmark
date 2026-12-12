import copy
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from tools.unimodal_multiseed_benchmark import configs,plan,skip_pilot_config,train_one
from tools.unimodal_benchmark import configs as seed100_configs
from rsbench_unimodal_multiseed.adapter import install
from rsbench_unimodal_multiseed.model import validate_config,build

torch.set_num_threads(2)

@pytest.mark.parametrize('seed',[101,102,103,104])
def test_twenty_recipes_and_no_pilot(seed,tmp_path):
    runtime=install()
    original=seed100_configs()
    selected={name:skip_pilot_config(cfg) for name,cfg in configs(seed).items()}
    result=plan(runtime,selected)
    assert len(result['experiments'])==5
    for record in result['experiments']:
        assert record['seed']==seed and record['pilot_epochs']==0
        assert (Path('/root/projects/rsfusion-benchmark')/record['config']).is_file()
    for name,cfg in selected.items():
        validate_config(cfg)
        assert cfg['seed']==cfg['init_seed']==seed
        differences={'seed','init_seed','protocol_version','experiment_cohort','recipe_status','pilot_waiver'}
        assert {k:v for k,v in cfg.items() if k not in differences}=={k:v for k,v in original[name].items() if k not in differences}
        assert runtime._prepare_training(cfg,pilot=False,skip_pilot=True)==100
        with patch.object(runtime,'train',return_value={}) as train:
            train_one(runtime,name,cfg,tmp_path/str(seed),torch.device('cpu'),False,True)
            assert train.call_count==1 and train.call_args.kwargs=={'skip_pilot':True}
        assert not (tmp_path/str(seed)/name/'pilot').exists()
    wrong=copy.deepcopy(selected['whu_rgb']);wrong['init_seed']=100
    with pytest.raises(ValueError):validate_config(wrong)


def test_seeds_change_initial_head_and_support_backward():
    hashes=[]
    for seed in (101,102,103,104):
        cfg=configs(seed)['whu_rgb']
        model=build(cfg)
        hashes.append(model.identity['initial_head_hash'])
        logits=model(torch.zeros(2,3,256,256),torch.full((2,1,256,256),float('nan')))
        loss=model.loss_from_logits(logits,torch.zeros(2,256,256,dtype=torch.long))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(set(hashes))==4
