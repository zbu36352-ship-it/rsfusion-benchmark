"""Read real train data, one CPU or CUDA/AMP update at actual B16, tiled validation, fusion FLOPs.
No test split is evaluated and no training checkpoints are produced.
"""
import sys,json,gc,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,yaml
from rsbench_innovation.model import build,validate_config
from rsbench_innovation import runtime
from rsbench_innovation.flops import measure,require_complete
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
WATCHED=['rsbench_innovation/model.py','rsbench_innovation/mamba2_1102.py','rsbench_innovation/cmss_1102.py','rsbench_innovation/flops.py','rsbench_innovation/flops_ops.py']
source_at_start={n:runtime.file_sha(ROOT/n) for n in WATCHED}

name=sys.argv[1];dataset=sys.argv[2] if len(sys.argv)>2 else 'whu'
device=torch.device(sys.argv[3] if len(sys.argv)>3 else 'cpu')
cfg=yaml.safe_load((ROOT/f'configs/innovation/resnet18/{dataset}/full/{name}_r18_fpn64_seed100.yaml').read_text())
validate_config(cfg);runtime.seed_all(100)
loader=runtime.make_loader(cfg,'train',0);a,b,t,ids=next(iter(loader))
assert len(a)==16
a,b,t=a.to(device),b.to(device),t.to(device)
model=build(cfg).to(device);model.train();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
with torch.autocast(device.type,enabled=device.type=='cuda' and cfg['amp']):
 logits=model(a,b);assert logits.shape==(16,cfg['classes'],256,256)
 loss=model.loss_from_logits(logits,t)
assert torch.isfinite(loss)
scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale']) if device.type=='cuda' and cfg['amp'] else None
if scaler is None:loss.backward()
else:scaler.scale(loss).backward();scaler.unscale_(optimizer)
missing=[n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
expected=['fusion.'+n for n in model.fusion.metadata.get('source_nondifferentiable_parameters',[])]
assert sorted(missing)==sorted(expected),(missing,expected)
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
edge_grad=[n for n,p in model.named_parameters() if 'edge' in n and p.grad is not None and p.grad.abs().sum()>0]
torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
if scaler is None:optimizer.step()
else:
 old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=old_scale,'AMP update skipped'
optimizer.zero_grad(set_to_none=True)
result={'status':'PASS','scope':str(device).upper()+'_REAL_BATCH16_SINGLE_UPDATE_NOT_PILOT_NOT_ACCURACY','device':str(device),'amp_executed':device.type=='cuda' and cfg['amp'],'method':name,'dataset':dataset,'samples':16,'loss':float(loss.detach()),'output_shape':list(logits.shape),'params':model.parameter_breakdown(),'edge_nonzero_gradient_names':edge_grad,'source_nondifferentiable_parameters':missing,'validation_test_metrics_not_measured':True}
del logits,loss,optimizer,a,b,t;gc.collect();model.eval()
a,b,t,ids=next(iter(runtime.make_loader(cfg,'val',0)));a,b,t=a.to(device),b.to(device),t.to(device)
with torch.inference_mode(),torch.autocast(device.type,enabled=device.type=='cuda' and cfg['amp']):
 z=runtime.predict_evaluation(cfg,model,a,b);assert z.argmax(1).shape==t.shape and torch.isfinite(z).all()
result['stitched_validation_output_shape']=list(z.shape)
del z,a,b,t;gc.collect()
flops=require_complete(measure(cfg,device,model))
result['GFLOPs_fusion']=flops['GFLOPs_fusion'];result['unsupported_count']=flops['unsupported_count']
assert all(runtime.file_sha(ROOT/n)==sha for n,sha in source_at_start.items()),'Implementation changed during verification'
result['implementation_sha256']=source_at_start
result['config_sha256']=runtime.digest(cfg)
out=ROOT/'reports/mamba2_1102';out.mkdir(parents=True,exist_ok=True)
suffix='' if device.type=='cpu' else '_cuda_amp'
runtime.write_json(out/f'{dataset}_{name}{suffix}_check.json',result)
runtime.write_json(out/f'{dataset}_{name}{suffix}_gflops.json',flops)
print(json.dumps(result),flush=True)
