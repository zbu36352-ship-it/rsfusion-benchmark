"""One real B16 reconstruction update, complement/loss/gradient checks and reference cost; not pretraining."""
import sys,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,yaml
from rsbench_innovation import runtime
from rsbench_innovation.model import build
from rsbench_innovation.mamba2_1102 import CMSSPretrainer
from rsbench_innovation.cmss_1102 import reconstruction_cost
name=sys.argv[1];device=torch.device(sys.argv[2] if len(sys.argv)>2 else 'cpu');torch.set_num_threads(2);runtime.seed_all(100)

WATCHED=['rsbench_innovation/model.py','rsbench_innovation/mamba2_1102.py','rsbench_innovation/cmss_1102.py','rsbench_innovation/flops.py','rsbench_innovation/flops_ops.py']
source_at_start={n:runtime.file_sha(ROOT/n) for n in WATCHED}
cfg=yaml.safe_load((ROOT/f'configs/innovation/resnet18/{name}/full/mcfmamba_r18_fpn64_seed100.yaml').read_text())
a,b,target,ids=next(iter(runtime.make_loader(cfg,'train',0)));assert len(a)==16;a,b=a.to(device),b.to(device)
model=CMSSPretrainer(build(cfg)).to(device).train();optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale']) if device.type=='cuda' and cfg['amp'] else None
with torch.autocast(device.type,enabled=scaler is not None):out,loss,masks=model(a,b)
assert out.shape==(16,4,256,256) and torch.isfinite(out).all() and torch.isfinite(loss)
assert torch.equal(masks[0]+masks[1],torch.ones_like(masks[0]))
if scaler is None:loss.backward()
else:scaler.scale(loss).backward();scaler.unscale_(optimizer)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
if scaler is None:optimizer.step()
else:
 old=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=old,'CMSS AMP update skipped'
result={'status':'PASS','scope':'REAL_BATCH16_SINGLE_CMSS_UPDATE_NOT_PRETRAINING_NOT_ACCURACY','dataset':name,'device':str(device),'amp_executed':scaler is not None,'samples':16,'loss':float(loss.detach()),'shape':list(out.shape),'labels_used':False,'mask_ratio':.5,'mask_patch_size':32,'model_patch_size':4,'all_gradients_finite':True,'extra_budget':True}
optimizer.zero_grad(set_to_none=True);del out,loss,a,b,optimizer;gc.collect()
cost=reconstruction_cost(cfg,device,model);result['GFLOPs_fusion_plus_reconstruction_reference']=cost['GFLOPs_fusion'];result['unsupported_count']=cost['unsupported_count']
assert all(runtime.file_sha(ROOT/n)==sha for n,sha in source_at_start.items()),'Implementation changed during verification'
result['implementation_sha256']=source_at_start
folder=ROOT/'reports/mamba2_1102';suffix='' if device.type=='cpu' else '_cuda_amp';runtime.write_json(folder/f'{name}_cmss{suffix}_check.json',result);runtime.write_json(folder/f'{name}_cmss{suffix}_gflops.json',cost);print(result,flush=True)
