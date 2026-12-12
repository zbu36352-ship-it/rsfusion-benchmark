import torch,pytest
from torch import nn
from rsbench_m.registry import METHODS,preflight,ReproductionBlocked
from rsbench_m.protocol import validate_output,objective,profile
from rsbench_m.engine import Confusion,Batch,train_epoch,comparison_signature


def test_catalog_exactly_14_m_rows():
    assert len(METHODS)==14
    assert sorted(m.workbook_id for m in METHODS.values())==[4,5,6,7,8,9,10,11,12,13,14,18,19,24]


def test_m3_dense_task_not_single_cls():assert METHODS['m3amba'].task=='masked_pixel_classification'


def test_no_fake_dense_output():
    with pytest.raises(ValueError):validate_output({'method':'cmfnet'},torch.zeros(2,7),2)


def test_classes_and_grid_checked():
    with pytest.raises(ValueError):validate_output({'method':'phfnet','model':{'num_classes':7}},torch.zeros(1,8,16,16),1)
    with pytest.raises(ValueError):validate_output({'method':'phfnet','expected_output_hw':[32,32]},torch.zeros(1,7,16,16),1)


def test_native_objective_cannot_be_replaced_by_ce():
    with pytest.raises(ReproductionBlocked):objective({'method':'pad'},nn.Identity(),(torch.zeros(1,3,8,8),),torch.zeros(1,8,8,dtype=torch.long),torch.zeros(1,7,8,8))


def test_cmf_nll_and_phf_ignore():
    target=torch.tensor([[[0,-1],[1,0]]]);logits=torch.randn(1,2,2,2,requires_grad=True)
    actual=objective({'method':'phfnet'},nn.Identity(),(),target,logits)
    torch.testing.assert_close(actual,nn.functional.cross_entropy(logits,target,ignore_index=-1))
    logprob=logits.log_softmax(1);safe=target.clamp_min(0)
    torch.testing.assert_close(objective({'method':'cmfnet'},nn.Identity(),(),safe,logprob),nn.functional.nll_loss(logprob,safe))


def test_ignore_override_not_silent():
    with pytest.raises(ReproductionBlocked):objective({'method':'phfnet','loss':{'ignore_index':255}},nn.Identity(),(),torch.zeros(1,2,2,dtype=torch.long),torch.randn(1,2,2,2))


def test_random_model_profile_blocked():
    with pytest.raises(ReproductionBlocked):profile({'purpose':'graph_check'},nn.Identity(),[torch.zeros(1,3,8,8)])


def test_paper_ready_booleans_not_evidence():
    r=preflight({'method':'phfnet','purpose':'benchmark','data_ready':True,'paper_config_verified':True})
    assert r['status']=='BLOCKED'
    assert any('SHA256' in x for x in r['blockers'])


def test_metrics_global_confusion_and_ignore():
    metric=Confusion(2,-1);target=torch.tensor([[[0,1],[-1,0]]]);logits=torch.tensor([[[[3.,0.],[9.,3.]],[[0.,3.],[0.,0.]]]])
    metric.update(logits,target);r=metric.compute();assert r['mIoU']==1 and r['OA']==1
    assert sum(map(sum,r['confusion_matrix']))==3


def test_external_masking_step_not_omitted():
    with pytest.raises(ReproductionBlocked):train_epoch({'method':'mobanet'},nn.Linear(2,2),[],None)


def test_comparison_identity_not_cross_task():
    c=dict(task='segmentation',dataset_sha256='data',split_protocol_sha256='split',input_modalities=['RGB','SAR'],
           input_resolution=[256,256],pretraining_budget_group='none',label_mapping_sha256='labels',metric_scope='dense')
    assert comparison_signature(c)!=comparison_signature(dict(c,task='patch_classification'))
    with pytest.raises(ValueError):comparison_signature({'task':'segmentation'})


def test_m2_native_kwargs_class_count():
    with pytest.raises(ValueError):validate_output({'method':'m2_dino','model':{'native_kwargs':{'num_classes':7}}},torch.zeros(2,8,64,64),2)


def test_diagnostic_mode_not_benchmark():
    r=preflight({'method':'m2_dino','purpose':'benchmark','model':{'graph_only':True}})
    assert any('Diagnostic' in issue for issue in r['blockers'])


def test_direct_profile_does_own_preflight():
    with pytest.raises(ReproductionBlocked,match='SHA256'):
        profile({'method':'phfnet','purpose':'benchmark'},nn.Identity(),[torch.zeros(1,3,8,8)])


def test_moba_eval_explicitly_selects_inference_graph():
    from rsbench_m.specialized import _moba_interface
    class Native(nn.Module):
        def forward(self, x, y, mode='Train'):return mode
    model=_moba_interface(Native());x=torch.zeros(1)
    assert model(x,x)=='Train'
    assert model.eval()(x,x)=='Test'
