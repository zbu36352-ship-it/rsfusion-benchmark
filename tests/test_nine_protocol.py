import copy
from pathlib import Path
import pytest
import yaml
from tools.nine_benchmark import METHODS,SEEDS,validate_config,differences
from rsbench.fusion import Fusion
import torch


def base():return yaml.safe_load(Path('configs/pie_concat_100_resume.yaml').read_text())


def test_fixed_protocol_and_three_seeds():
    assert SEEDS==(2026,2027,2028)
    for method in METHODS:
        for seed in SEEDS:validate_config(dict(base(),method=method,seed=seed,init_seed=seed))


@pytest.mark.parametrize('changes',[{'feedback':True},{'fusion_stages':[0,1,2,3]},{'epochs':50},{'batch_size':8},{'train_crop':512},{'seed':2029,'init_seed':2029},{'seed':2030,'init_seed':2030},{'seed':2031,'init_seed':2031},{'normalization':{'opt':{'scale':None},'sar':{'scale':None}}}])
def test_drift_is_rejected(changes):
    with pytest.raises(ValueError):validate_config(dict(base(),**changes))


def test_json_label_keys_do_not_falsely_invalidate_completed_runs():
    a=base();b=copy.deepcopy(a);b['label_map']={str(k):v for k,v in a['label_map'].items()}
    assert not differences(a,b)
    b['label_map']['0']=255
    assert 'label_map' in differences(a,b)


def test_mean_is_not_add():
    x=torch.ones(2,64,4,4);y=x*3
    mean=Fusion('mean',64)(x,y)[2];add=Fusion('add',64)(x,y)[2]
    torch.testing.assert_close(mean,torch.full_like(x,2));torch.testing.assert_close(add,torch.full_like(x,4))
