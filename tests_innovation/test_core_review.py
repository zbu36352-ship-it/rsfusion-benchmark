"""Independent edge-case tests for shared-head innovation training contracts."""
import copy
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from rsbench_innovation.model import InnovationModel,validate_config
from rsbench_innovation import runtime

ROOT=Path(__file__).resolve().parents[1]

def bare_moba():
    model=InnovationModel.__new__(InnovationModel);nn.Module.__init__(model)
    model.method='mobanet_r18_fpn64';model.config={'classes':3}
    model.aux_loss=torch.tensor(0.);model._mcrm_loss=None
    return model


def test_mcrm_zero_hard_and_all_ignore_are_finite_zero_auxiliary_objectives():
    for target in (torch.tensor([[[0,1],[2,0]],[[1,2],[0,1]]]),torch.full((2,2,2),255)):
        model=bare_moba()
        logits=torch.full((2,3,2,2),-2.)
        if (target!=255).any():logits.scatter_(1,target[:,None],3.)
        logits.requires_grad_()
        aux={k:torch.randn_like(logits,requires_grad=True) for k in ('opt','sar')}
        model._aux_logits=aux
        original=target.clone();parts=model.loss_components(logits,target)
        assert parts['fusion'][0].item()==0
        loss=sum(value/(n if n>0 else 1)*w for value,n,w in parts.values())
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
        for x in aux.values():
            assert x.grad is not None and torch.equal(x.grad,torch.zeros_like(x))
        assert torch.equal(target,original)


def test_mcrm_hard_selection_is_from_main_prediction_and_does_not_change_main_ce_gradient():
    model=bare_moba()
    logits=torch.tensor([[[[3.,-1.]],[[0.,4.]],[[1.,0.]]],
                         [[[2.,0.]],[[0.,1.]],[[1.,4.]]]],requires_grad=True)
    target=torch.tensor([[[0,0]],[[2,255]]])
    aux={k:torch.randn_like(logits,requires_grad=True) for k in ('opt','sar')}
    model._aux_logits=aux
    hard=(logits.detach().argmax(1)!=target)&(target!=255)
    assert int(hard.sum())==2
    t=target.masked_fill(~hard,255)
    expected=F.cross_entropy(logits,target,ignore_index=255)+.01*sum(F.cross_entropy(v,t,ignore_index=255) for v in aux.values())
    actual=model.loss_from_logits(logits,target)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual_main_grad=torch.autograd.grad(actual,logits,retain_graph=True)[0]
    ce_main_grad=torch.autograd.grad(F.cross_entropy(logits,target,ignore_index=255),logits)[0]
    torch.testing.assert_close(actual_main_grad,ce_main_grad,rtol=0,atol=0)
    assert model.objective_denominators(target)=={'main':3,'fusion':2}


def test_every_registered_config_keeps_exact_head_and_explicit_smallbatch_mcrm_policy():
    paths=sorted((ROOT/'configs/innovation/resnet18/pie/full').glob('*_seed202*.yaml'))
    assert len(paths)==30
    seen={}
    for path in paths:
        cfg=yaml.safe_load(path.read_text());validate_config(cfg)
        assert cfg['head']=='fpn64' and cfg['backbone']=='resnet18'
        seen.setdefault(cfg['method'],set()).add(cfg['seed'])
        if cfg['method']=='mobanet_r18_fpn64':
            assert cfg['microbatch']==2 and cfg['mechanism']['mcrm_ratio']==1
        for bad in ('paper_specific','FPN32'):
            altered=copy.deepcopy(cfg);altered['head']=bad
            with pytest.raises(ValueError):validate_config(altered)
    assert len(seen)==10 and all(v=={2026,2027,2028} for v in seen.values())


def test_new_source_snapshot_includes_exact_shared_head_host_and_innovation_implementations():
    lock=runtime.source_lock();files=lock['files']
    for path in ('rsbench/model.py','rsbench_mechanism/backbone.py','rsbench_innovation/model.py',
                 'rsbench_innovation/stage.py','rsbench_innovation/runtime.py','tools/innovation_benchmark.py'):
        assert path in files
        assert files[path]==runtime.file_sha(ROOT/path)
    assert any(p.startswith('third_party_innovation/') for p in files)
    assert any(p.startswith('rsbench_faithful_v2/vendor_esanet/') for p in files)



@pytest.fixture
def pinned_pilot(tmp_path,monkeypatch):
    import json
    cfg=yaml.safe_load((ROOT/'configs/innovation/resnet18/pie/full/cmx_r18_fpn64_seed2026.yaml').read_text())
    pilot_cfg=copy.deepcopy(cfg);pilot_cfg['pilot_epochs']=1
    path=tmp_path/'receipt.json'
    snapshot=tmp_path/'config.json'
    snapshot.write_text(json.dumps(pilot_cfg))
    data={'fingerprint_sha256':'fixed-data','splits':{'counts':{'train':20}}}
    receipt={'status':'COMPLETED','scope':'PILOT_NOT_BENCHMARK','config_sha256':runtime.digest(pilot_cfg),
             'source_sha256':'fixed-source','identity':{'method':cfg['method']},'seeds':[cfg['seed']],
             'data':data,'epochs_completed':1,
             'history':[{'epoch':1,'train':{'optimizer_steps':2,'amp_skipped_updates':0,'CE':1.2},
                         'val':{'mIoU':.2}}]}
    monkeypatch.setattr(runtime,'source_lock',lambda:{'sha256':'fixed-source'})
    monkeypatch.setattr(runtime,'data_identity',lambda _:data)
    cfg['recipe_status']='LOCKED'
    def save(value=receipt):
        path.write_text(json.dumps(value))
        cfg['pilot_receipt']={'path':str(path),'sha256':runtime.file_sha(path)}
    save()
    return cfg,receipt,path,snapshot,save


def test_completed_pinned_same_graph_data_recipe_pilot_unlocks_full_training(pinned_pilot):
    cfg,receipt,*_=pinned_pilot
    assert runtime.validate_pilot_receipt(cfg)==receipt
    assert runtime._prepare_training(cfg,pilot=False)==100


@pytest.mark.parametrize('mode',['missing_record','missing_path','wrong_sha','missing_snapshot','snapshot_hash','different_recipe'])
def test_pilot_missing_faked_or_recipe_mismatched_evidence_rejected(pinned_pilot,mode):
    import json
    cfg,receipt,path,snapshot,save=pinned_pilot
    if mode=='missing_record':cfg.pop('pilot_receipt')
    elif mode=='missing_path':path.unlink()
    elif mode=='wrong_sha':cfg['pilot_receipt']['sha256']='not-the-content-hash'
    elif mode=='missing_snapshot':snapshot.unlink()
    elif mode=='snapshot_hash':snapshot.write_text('{}')
    elif mode=='different_recipe':cfg['lr']=cfg['lr']*2
    with pytest.raises(ValueError):runtime._prepare_training(cfg,pilot=False)


@pytest.mark.parametrize('mode',[
    'not_completed','not_pilot','source','method','seed','data',
    'no_history','epochs_mismatch','too_many_epochs','zero_steps','skipped_amp','nan_ce','nan_miou'])
def test_hash_valid_but_incompatible_or_failed_pilot_rejected(pinned_pilot,mode):
    cfg,receipt,path,snapshot,save=pinned_pilot
    bad=copy.deepcopy(receipt)
    if mode=='not_completed':bad['status']='FAILED'
    elif mode=='not_pilot':bad['scope']='TRAINED_SHARED_BACKBONE_BENCHMARK'
    elif mode=='source':bad['source_sha256']='different-source'
    elif mode=='method':bad['identity']['method']='pad_r18_fpn64'
    elif mode=='seed':bad['seeds']=[2028]
    elif mode=='data':bad['data']={'fingerprint_sha256':'different-data'}
    elif mode=='no_history':bad['history']=[]
    elif mode=='epochs_mismatch':bad['epochs_completed']=2
    elif mode=='too_many_epochs':bad['epochs_completed']=3;bad['history']*=3
    elif mode=='zero_steps':bad['history'][0]['train']['optimizer_steps']=0
    elif mode=='skipped_amp':bad['history'][0]['train']['amp_skipped_updates']=1
    elif mode=='nan_ce':bad['history'][0]['train']['CE']=float('nan')
    elif mode=='nan_miou':bad['history'][0]['val']['mIoU']=float('nan')
    save(bad)  # Re-pin the edited bytes: rejection must inspect evidence, not just its hash.
    with pytest.raises(ValueError):runtime.validate_pilot_receipt(cfg)

