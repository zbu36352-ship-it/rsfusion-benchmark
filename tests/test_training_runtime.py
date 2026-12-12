import json
from pathlib import Path
import pytest
import torch
import yaml
import run


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU unavailable')
def test_amp_overflow_skips_update_without_advancing_scheduler(tmp_path,monkeypatch):
    cfg=yaml.safe_load(Path('configs/smoke.yaml').read_text())
    cfg['amp_init_scale']=1024.0
    original=run.F.cross_entropy
    calls=0
    def one_overflow(*args,**kwargs):
        nonlocal calls
        calls+=1
        loss=original(*args,**kwargs)
        return loss*1e10 if calls==1 else loss
    monkeypatch.setattr(run.F,'cross_entropy',one_overflow)
    out=tmp_path/'run'
    run.train(cfg,out,synthetic=True)
    summary=json.loads((out/'run_summary.json').read_text())
    history=json.loads((out/'history.json').read_text())
    assert summary['amp_skipped_updates']>=1
    assert summary['optimizer_steps']+summary['amp_skipped_updates']==calls
    assert history[0]['amp_skipped_updates']>=1
    checkpoint=torch.load(out/'best.pt',weights_only=False)
    assert checkpoint['scheduler']['last_epoch']==summary['optimizer_steps']


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU unavailable')
def test_validation_only_does_not_evaluate_test_split(tmp_path):
    cfg=yaml.safe_load(Path('configs/smoke.yaml').read_text())
    out=tmp_path/'pilot'
    run.train(cfg,out,synthetic=True,validation_only=True)
    assert not (out/'test_metrics.json').exists()
    assert (out/'validation_only.json').exists()
    assert not json.loads((out/'run_summary.json').read_text())['test_model_evaluation_performed']
    assert 'test' not in json.loads((out/'model_spec.json').read_text())['data_counts']
