import copy
import json
import random
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_mechanism_v2 import runtime as rt


class Tiny(nn.Module):
    def __init__(self,extra=0.,dropout=False):
        super().__init__();self.w=nn.Parameter(torch.tensor(.3));self.extra=extra
        self.dropout=nn.Dropout(.25) if dropout else nn.Identity()
    def forward(self,a,b):
        v=self.dropout(a)*self.w
        self.aux_loss=self.extra*self.w.square()
        return torch.cat([v,-v],1)
    def loss_from_logits(self,logits,target):
        ce=F.cross_entropy(logits,target,ignore_index=255) if (target!=255).any() else logits.sum()*0
        return ce+self.aux_loss


def batch(values,labels):
    a=torch.tensor(values,dtype=torch.float32).reshape(-1,1,1,2)
    y=torch.tensor(labels,dtype=torch.long).reshape(-1,1,2)
    return a,torch.zeros_like(a),y,[str(i) for i in range(len(a))]


def cfg(**overrides):
    result={'method':'mean','classes':2,'task':'segmentation','seed':2026,'backbone':'resnet18',
            'purpose':'graph_check','grad_clip':None,'amp':False,'accumulation_steps':2}
    result.update(overrides);return result


def test_accumulation_matches_valid_pixel_and_sample_weighted_reference():
    a=batch([[1,2]],[[0,255]])
    b=batch([[3,4],[5,6]],[[1,0],[255,1]])
    micro=Tiny(extra=.7);reference=copy.deepcopy(micro)
    opt=torch.optim.SGD(micro.parameters(),lr=.2)
    stats=rt.train_epoch(cfg(),micro,[a,b],opt)
    opt2=torch.optim.SGD(reference.parameters(),lr=.2)
    combined=tuple(torch.cat([a[i],b[i]]) if i<3 else a[i]+b[i] for i in range(4))
    logits=reference(combined[0],combined[1]);loss=reference.loss_from_logits(logits,combined[2])
    loss.backward();opt2.step()
    torch.testing.assert_close(micro.w,reference.w)
    assert stats['valid_labels']==4 and stats['samples']==3
    assert stats['optimizer_steps']==1


def test_last_partial_window_uses_actual_denominator():
    item=batch([[1,2]],[[0,1]])
    model=Tiny();opt=torch.optim.SGD(model.parameters(),lr=.1)
    stats=rt.train_epoch(cfg(accumulation_steps=8),model,[item],opt)
    reference=Tiny();opt2=torch.optim.SGD(reference.parameters(),lr=.1)
    reference.loss_from_logits(reference(item[0],item[1]),item[2]).backward();opt2.step()
    torch.testing.assert_close(model.w,reference.w)
    assert stats['optimizer_steps']==1


class RandomDataset:
    def __len__(self): return 4
    def __getitem__(self,index):
        x=torch.tensor([torch.rand(()).item(),random.random(),np.random.rand(),float(index)]).view(1,2,2)
        return x,x.clone(),torch.zeros(2,2,dtype=torch.long),str(index)


def test_augmentation_independent_of_model_rng_and_preserves_rng_streams():
    data=rt.EpochDataset(RandomDataset(),2026,epoch=3)
    rt.seed_all(55);state=rt.rng_state();first=data[2][0]
    after=rt.rng_state()
    assert torch.equal(state['torch'],after['torch'])
    assert state['python']==after['python']
    assert np.array_equal(state['numpy'][1],after['numpy'][1])
    torch.rand(100);random.random();np.random.rand(100)
    torch.testing.assert_close(data[2][0],first,rtol=0,atol=0)
    assert not torch.equal(rt.EpochDataset(RandomDataset(),2026,epoch=4)[2][0],first)


def test_patch_center_scope_explicit_and_shape_scalar():
    data=rt.EpochDataset(RandomDataset(),2026,'patch_classification')
    assert data[0][2].ndim==0
    with pytest.raises(ValueError):
        rt.validate(cfg(task='patch_classification'))


def test_epoch_boundary_resume_restores_rng_optimizer_and_scheduler(tmp_path):
    item=batch([[1,2],[3,4]],[[0,1],[1,0]])
    rt.seed_all(2026)
    model=Tiny(dropout=True);opt=torch.optim.AdamW(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:.95**s)
    rt.train_epoch(cfg(),model,[item],opt,scheduler)
    rt.save_checkpoint(tmp_path/'last.pt',model,opt,scheduler,None,0,{'fixed':'identity'},[],.1,torch.device('cpu'))
    rt.train_epoch(cfg(),model,[item],opt,scheduler)
    expected=model.w.detach().clone();expected_lr=scheduler.get_last_lr()
    torch.rand(200)
    recovered=Tiny(dropout=True);opt2=torch.optim.AdamW(recovered.parameters(),lr=.01)
    scheduler2=torch.optim.lr_scheduler.LambdaLR(opt2,lambda s:.95**s)
    restored=rt.load_checkpoint(tmp_path/'last.pt',recovered,opt2,scheduler2,None,{'fixed':'identity'},torch.device('cpu'))
    assert restored['epoch_completed']==0
    rt.train_epoch(cfg(),recovered,[item],opt2,scheduler2)
    torch.testing.assert_close(recovered.w,expected,rtol=0,atol=0)
    assert scheduler2.get_last_lr()==expected_lr
    with pytest.raises(ValueError,match='identity changed'):
        rt.load_checkpoint(tmp_path/'last.pt',recovered,opt2,scheduler2,None,{'fixed':'different'},torch.device('cpu'))


class SkipScaler:
    def __init__(self): self.value=16
    def scale(self,loss): return loss
    def unscale_(self,opt): pass
    def get_scale(self): return self.value
    def step(self,opt): pass
    def update(self): self.value/=2


def test_amp_skipped_update_does_not_advance_scheduler():
    item=batch([[1,2]],[[0,1]])
    model=Tiny();original=model.w.detach().clone();opt=torch.optim.SGD(model.parameters(),lr=.1)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:.9**s)
    before=scheduler.last_epoch
    stats=rt.train_epoch(cfg(),model,[item],opt,scheduler,SkipScaler())
    torch.testing.assert_close(model.w,original,rtol=0,atol=0)
    assert scheduler.last_epoch==before
    assert stats['amp_skipped_updates']==1 and stats['optimizer_steps']==0


def benchmark_cfg(**overrides):
    c=cfg(purpose='benchmark',backbone_checkpoint={'path':'pinned.pth','sha256':'0'*64},microbatch=2,
          accumulation_steps=8,effective_batch_size=16,epochs=100,recipe_status='UNVERIFIED')
    c['implementation_version']='shared_mechanism_v2_norm_contract_20261016'
    c.update(overrides);return c


def test_training_recipe_gate_and_pilot_budget():
    with pytest.raises(ValueError,match='LOCKED'): rt._prepare_training(benchmark_cfg(),False)
    assert rt._prepare_training(benchmark_cfg(pilot_epochs=99),True)==2
    with pytest.raises(ValueError,match='effective_batch_size'):
        rt._prepare_training(benchmark_cfg(microbatch=1),True)
    assert rt._prepare_training(benchmark_cfg(recipe_status='LOCKED'),False)==100


def test_profile_rejects_pilot_without_allocating_or_building(tmp_path,monkeypatch):
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps({'status':'COMPLETED','scope':'PILOT_NOT_BENCHMARK'}))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    with pytest.raises(ValueError,match='nonpilot'):
        rt.profile(benchmark_cfg(),torch.device('cuda'),tmp_path/'checkpoint.pt',receipt)


def test_resume_rejects_identity_before_overwriting_run_files(tmp_path,monkeypatch):
    locks=tmp_path/'locks.json';locks.write_text('{"original":true}')
    config=tmp_path/'config.json';config.write_text('ORIGINAL_CONFIG')
    monkeypatch.setattr(rt,'data_identity',lambda cfg:{'test':'data'})
    monkeypatch.setattr(rt,'source_lock',lambda:{'files':{},'sha256':'source'})
    with pytest.raises(ValueError,match='before mutation'):
        rt.train(benchmark_cfg(),torch.device('cpu'),tmp_path,pilot=True,resume=tmp_path/'last.pt')
    assert config.read_text()=='ORIGINAL_CONFIG'
    assert locks.read_text()=='{"original":true}'


def test_global_metrics_use_confusion_not_mean_of_batches():
    model=Tiny()
    items=[batch([[1,2]],[[0,255]]),batch([[3,4],[5,6]],[[1,1],[1,1]])]
    result=rt.evaluate(cfg(),model,items)
    assert result['confusion_matrix']==[[1,0],[4,0]]
    assert result['OA']==pytest.approx(.2)
    assert result['mIoU']==pytest.approx(.1)


def test_nonfinite_gradient_rejected():
    item=batch([[1,2]],[[0,1]])
    model=Tiny();model.w.register_hook(lambda grad:torch.full_like(grad,float('nan')))
    with pytest.raises(FloatingPointError,match='gradients'):
        rt.train_epoch(cfg(),model,[item],torch.optim.SGD(model.parameters(),lr=.1))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_sample_augmentation_does_not_reseed_cuda_rng():
    torch.cuda.manual_seed_all(1234)
    before=torch.cuda.get_rng_state_all()
    rt.EpochDataset(RandomDataset(),2026,epoch=3)[1]
    after=torch.cuda.get_rng_state_all()
    assert all(torch.equal(a,b) for a,b in zip(before,after))


def test_source_lock_includes_installed_host_and_ast_input():
    result=rt.source_lock()
    external=result['external_host_source']
    assert external['torchvision_version']
    assert len(external['attention_AST_input_sha256'])==64
    for name in ('torchvision_resnet','torchvision_swin'):
        assert rt.file_sha(external[name]['path'])==external[name]['sha256']


def test_patch_validation_context_keeps_registered_crop_not_whole_tile():
    from rsbench_mechanism_v2.runtime import EpochDataset
    class Underlying:
        cfg={'train_crop':4}
        def __len__(self):return 1
        def __getitem__(self,index):
            a=torch.arange(64).reshape(1,8,8).float()
            return a.repeat(3,1,1),a,torch.arange(64).reshape(8,8),'tile'
    a,b,y,_=EpochDataset(Underlying(),2026,'patch_classification')[0]
    assert a.shape==(3,4,4) and b.shape==(1,4,4)
    assert y.item()==36 and b[0,2,2]==36
