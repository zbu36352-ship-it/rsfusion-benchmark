from pathlib import Path
import json,copy,sys,yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import torch
from rsbench_mechanism.model import build
from rsbench_mechanism.runtime import make_loader,train_epoch,save_checkpoint,load_checkpoint,digest,source_lock

torch.set_num_threads(2)
cfg=yaml.safe_load((R/'configs/mechanism/resnet18/pie/full/mean_seed2026.yaml').read_text())
cfg.update(workers=0,training_group='frozen',accumulation_steps=1,amp=False)
real_batch=next(iter(make_loader(cfg,'train',0)))
model=build(cfg)
def components(m):
 o=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4,weight_decay=.01)
 s=torch.optim.lr_scheduler.LambdaLR(o,lambda step:(1-min(step,10)/10)**.9)
 return o,s
optimizer,scheduler=components(model)
first=train_epoch(cfg,model,[real_batch],optimizer,scheduler)
folder=R/'reports/mechanism_setup/recovery_integration';folder.mkdir(exist_ok=True)
locks={'config_sha256':digest(cfg),'source':source_lock(),'scope':'REAL_BATCH_SHORT_OPTIMIZER_RECOVERY_TEST_NOT_BENCHMARK'}
save_checkpoint(folder/'last.pt',model,optimizer,scheduler,None,0,locks,[first],.0,torch.device('cpu'))
second=train_epoch(cfg,model,[real_batch],optimizer,scheduler)
expected={k:v.detach().clone() for k,v in model.head.state_dict().items()}
expected_scheduler=copy.deepcopy(scheduler.state_dict())
restored_model=build(cfg);ro,rs=components(restored_model)
state=load_checkpoint(folder/'last.pt',restored_model,ro,rs,None,locks,torch.device('cpu'))
resumed=train_epoch(cfg,restored_model,[real_batch],ro,rs)
for key,value in expected.items():torch.testing.assert_close(value,restored_model.head.state_dict()[key],rtol=0,atol=0)
assert expected_scheduler==rs.state_dict()
assert second==resumed
report={'status':'PASS','scope':'REAL_PIE_TWO_OPTIMIZER_UPDATES_AND_CHECKPOINT_RECOVERY_TEST_ONLY','ranking_eligible':False,'device':'cpu','backbone':'resnet18','training_group':'frozen','batch':2,'epoch_boundary_restore_exact':True,'head_tensor_count':len(expected),'first':first,'uninterrupted_second':second,'resumed_second':resumed,'real_sample_ids':list(real_batch[-1]),'warning':'Deliberately short integration helper test, not an epoch or effective16 benchmark run'}
(folder/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
