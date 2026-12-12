"""V2 provenance and independent inference-policy regression tests."""
import copy
import json
import pytest
import torch
from torch import nn
from rsbench_mechanism_v2 import runtime as rt


def test_source_lock_includes_executed_helpers_and_v2_cli(tmp_path,monkeypatch):
    paths=['rsbench_mechanism_v2/model.py','rsbench/data.py','rsbench_m/interaction.py',
           'rsbench_m/pyramid.py','rsbench_m/engine.py','third_party_m/source.py',
           'tools/mechanism_benchmark_v2.py','tools/mechanism_benchmark.py']
    for rel in paths:
        p=tmp_path/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(rel)
    monkeypatch.setattr(rt,'ROOT',tmp_path)
    first=rt.source_lock()
    assert set(first['files'])==set(paths[:-1])
    (tmp_path/'rsbench_m/interaction.py').write_text('changed author AST loader')
    assert rt.source_lock()['sha256']!=first['sha256']


def test_precision_policy_does_not_mutate_training_config():
    cfg={'amp':True,'seed':2026};before=copy.deepcopy(cfg);training_sha=rt.digest(cfg)
    fp32=rt.profile_settings(256)
    amp=rt.profile_settings(256,'amp')
    assert fp32['precision']=='fp32' and fp32['amp_dtype'] is None
    assert amp['amp_dtype']=='float16'
    assert rt.digest(fp32)!=rt.digest(amp)
    assert rt.digest(cfg)==training_sha and cfg==before
    with pytest.raises(ValueError,match='precision'):rt.profile_settings(256,'bf16')


@pytest.mark.parametrize('field',['source','config_sha256','data','pilot'])
def test_profile_rejects_checkpoint_lock_changes(field):
    cfg={'amp':True};source={'sha256':'verified','files':{'rsbench_m/interaction.py':'abc'}}
    data={'fingerprint_sha256':'verified-data'}
    state={'locks':{'config_sha256':rt.digest(cfg),'source':source,'data':data,'pilot':False}}
    rt.validate_profile_checkpoint(state,cfg,source,data)
    changed=copy.deepcopy(state);changed['locks'][field]='changed'
    with pytest.raises(ValueError):rt.validate_profile_checkpoint(changed,cfg,source,data)


@pytest.mark.parametrize('changed_at',[1,2,3])
def test_training_source_drift_cannot_create_completed_receipt(tmp_path,monkeypatch,changed_at):
    # Actual training orchestration and serialization, mocked numerical batch only.
    from rsbench_mechanism_v2 import model as model_module
    class Tiny(nn.Module):
        def __init__(self):super().__init__();self.w=nn.Parameter(torch.ones(()));self.identity={}
    monkeypatch.setattr(model_module,'build',lambda cfg:Tiny())
    monkeypatch.setattr(rt,'_prepare_training',lambda cfg,pilot:1)
    monkeypatch.setattr(rt,'data_identity',lambda cfg:{'fingerprint_sha256':'data'})
    monkeypatch.setattr(rt,'make_loader',lambda *a:[None])
    monkeypatch.setattr(rt,'train_epoch',lambda *a:{'optimizer_steps':1})
    monkeypatch.setattr(rt,'evaluate',lambda *a:{'mIoU':0.5})
    monkeypatch.setattr(rt,'executed_comparison_signature',lambda *a:'signature')
    calls=[]
    def source():
        n=len(calls);calls.append(n)
        return {'sha256':'old' if n<changed_at else 'changed','files':{'rsbench_m/engine.py':str(n>=changed_at)}}
    monkeypatch.setattr(rt,'source_lock',source)
    run=tmp_path/'run'
    with pytest.raises(ValueError,match='Source changed during execution'):
        rt.train({'seed':2026,'lr':1e-4},torch.device('cpu'),run,pilot=True)
    assert not (run/'receipt.json').exists()
    assert json.loads((run/'failure.json').read_text())['status']=='FAILED'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA diagnostic autocast verification')
def test_gpu_check_uses_configured_amp_and_reports_gradient_scope(monkeypatch):
    from rsbench_mechanism_v2 import model as model_module
    from torch.nn import functional as F
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.conv=nn.Conv2d(4,2,1);self.identity={};self.output_dtype=None
        def forward(self,a,b):
            logits=self.conv(torch.cat([a,b],1));self.output_dtype=logits.dtype;return logits
        def loss_from_logits(self,logits,target):return F.cross_entropy(logits,target)
    tiny=Tiny()
    monkeypatch.setattr(model_module,'build',lambda cfg:tiny)
    monkeypatch.setattr(rt,'validate',lambda cfg:None)
    monkeypatch.setattr(rt,'source_lock',lambda:{'sha256':'diagnostic'})
    result=rt.check({'amp':True,'classes':2,'train_crop':8,'microbatch':2},torch.device('cuda'),backward=True)
    assert tiny.output_dtype==torch.float16
    assert result['diagnostic_precision']=='amp_float16'
    assert result['diagnostic_grad_parameter_numel']==10
    assert 'single diagnostic batch' in result['diagnostic_gradient_scope']
