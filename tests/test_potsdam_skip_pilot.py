"""The user waiver skips only the pilot gate and remains Potsdam-specific."""
import copy
from pathlib import Path
import pytest
import yaml
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rsbench_innovation import runtime

ROOT=Path(__file__).resolve().parents[1]


def recipe():
    cfg=yaml.safe_load((ROOT/'configs/innovation/resnet18/potsdam/full/concat_r18_fpn64_seed100.yaml').read_text())
    cfg['recipe_status']='USER_WAIVED_PILOT'
    cfg['pilot_waiver']={'authorization':'explicit_user_request','reason':'Explicit user request, no pilot'}
    return cfg


def test_explicit_waiver_allows_full100_and_does_not_call_pilot(monkeypatch):
    def forbidden(_):raise AssertionError('Pilot receipt should not be consulted')
    monkeypatch.setattr(runtime,'validate_pilot_receipt',forbidden)
    assert runtime._prepare_training(recipe(),False,True)==100


def test_waiver_still_requires_explicit_flag_and_authorization():
    cfg=recipe()
    with pytest.raises(ValueError,match='not LOCKED'):runtime._prepare_training(cfg,False)
    cfg.pop('pilot_waiver')
    with pytest.raises(ValueError,match='waiver record'):runtime._prepare_training(cfg,False,True)


def test_whu_and_wrong_budget_are_not_accepted():
    cfg=recipe();cfg['dataset']='WHU-OPT-SAR_PAD_RGB'
    with pytest.raises(ValueError,match='restricted'):runtime._prepare_training(cfg,False,True)
    cfg=recipe();cfg['epochs']=1
    with pytest.raises(ValueError,match='100epochs'):runtime._prepare_training(cfg,False,True)
    with pytest.raises(ValueError,match='mutually exclusive'):runtime._prepare_training(recipe(),True,True)
