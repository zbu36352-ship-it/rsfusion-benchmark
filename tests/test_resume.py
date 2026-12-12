import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
import run


class RandomizedSynthetic(run.SyntheticDataset):
    def __getitem__(self, i):
        opt,sar,label,name=super().__getitem__(i)
        # Exercise worker torch and NumPy augmentation streams, not just weights.
        opt=opt+float(np.random.uniform(-.1,.1))
        if torch.rand(())<.5:
            opt,sar,label=(z.flip(-1) for z in (opt,sar,label))
        return opt,sar,label,name


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU unavailable')
def test_epoch_resume_matches_uninterrupted_with_two_workers(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'SyntheticDataset',RandomizedSynthetic)
    cfg=yaml.safe_load(Path('configs/smoke.yaml').read_text())
    cfg.update(epochs=3,workers=2,persistent_workers=False,resumable=True,amp_init_scale=1024.0)
    full=tmp_path/'full'; split=tmp_path/'split'
    run.train(cfg,full,synthetic=True)
    run.train(cfg,split,synthetic=True,stop_after_epoch=1)
    assert (split/'paused.json').exists()
    assert not (split/'test_metrics.json').exists()
    run.train(cfg,split,synthetic=True,resume=split/'last.pt')
    a=torch.load(full/'last.pt',weights_only=False,map_location='cpu')
    b=torch.load(split/'last.pt',weights_only=False,map_location='cpu')
    for name,tensor in a['model'].items():
        assert torch.equal(tensor,b['model'][name]),name
    for pid,state in a['optimizer']['state'].items():
        for key,value in state.items():
            assert torch.equal(value,b['optimizer']['state'][pid][key]),(pid,key)
    assert a['scheduler']==b['scheduler']
    assert a['scaler']==b['scaler']
    assert a['global_step']==b['global_step']
    for name,state in a['rng']['loaders'].items():assert torch.equal(state,b['rng']['loaders'][name])
    for x,y in zip(a['history'],b['history']):
        for key in ['loss','ce_loss','aux_loss','lr','val']:assert x[key]==y[key],key
    assert json.loads((full/'test_metrics.json').read_text())==json.loads((split/'test_metrics.json').read_text())
    assert not (split/'paused.json').exists()


def test_resume_rejects_changed_total_budget(tmp_path):
    cfg=yaml.safe_load(Path('configs/smoke.yaml').read_text());cfg['resumable']=True
    output=tmp_path/'paused';output.mkdir()
    previous=copy.deepcopy(cfg);previous['epochs']=50
    torch.save({'resume_version':1,'resumable':True,'config':previous,'synthetic':True,'validation_only':False},output/'last.pt')
    with pytest.raises(ValueError,match='total epochs'):
        run.train(cfg,output,synthetic=True,resume=output/'last.pt')
