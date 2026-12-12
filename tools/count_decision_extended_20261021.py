import sys,json,hashlib,gc,fcntl,statistics
from pathlib import Path
import torch
root=Path('/root/projects/rsfusion-benchmark');sys.path[:0]=[str(root),str(root/'tools')]
from gflops_decision_counter_20261021 import ExpandedCounter
from rsbench_decision.model import DecisionBenchmarkModel
from rsbench_decision.provenance import source_lock
from rsbench.data import PairedDataset
from flops_report import profile_flops
out=root/'reports/decision_efficiency_20261021'
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
results=[]
with (root/'runs/.mechanism_selected10_gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for method in ['efn','df_fcn']:
  for seed in [2026,2027,2028]:
   run=root/'runs/pie_decision_resnet18_v1'/f'{method}_seed{seed}';checkpoint=run/'best.pt'
   saved=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=saved['config']
   assert saved['source_lock']==source_lock()
   model=DecisionBenchmarkModel(dict(cfg,pretrained=False)).cuda().eval();model.load_state_dict(saved['model'],strict=True)
   opt,sar,_,sample=PairedDataset(cfg['manifests']['val'],cfg,train=False)[0];opt,sar=opt[None].cuda(),sar[None].cuda()
   with torch.inference_mode():
    reference=model(opt,sar);torch.cuda.synchronize();counter=ExpandedCounter()
    with counter:observed=model(opt,sar)
    torch.cuda.synchronize();torch.testing.assert_close(reference,observed,rtol=1e-5,atol=1e-6)
    assert observed.shape==(1,6,256,256) and bool(observed.isfinite().all())
    logits=model.branch_logits(opt,sar);core=ExpandedCounter()
    with core:model.fuse_logits(*logits)
    partial=profile_flops(lambda:model.fuse_logits(*logits),1)
   record=dict(method=method,seed=seed,checkpoint=str(checkpoint),sample_id=sample,device=torch.cuda.get_device_name(),
    config=cfg,parameters=sum(p.numel() for p in model.parameters()),
    fusion_parameters=sum(p.numel() for p in model.fusion.parameters()) if hasattr(model,'fusion') else 0,
    source_lock=source_lock(),counter_sha256=hashlib.sha256((root/'tools/gflops_decision_counter_20261021.py').read_bytes()).hexdigest(),
    GPU_forward=True,FP32=True,TF32=False,batch=1,input_hw=[256,256],model=counter.result(),decision=core.result(),decision_partial=partial)
   (out/f'{method}_seed{seed}_extended.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
   print('COUNTED',method,seed,record['model']['GFLOPs_expanded_per_image'],'UNKNOWN',list(counter.unknown),list(core.unknown),flush=True)
   results.append(record)
   del model,saved,opt,sar,reference,observed,logits,counter,core;gc.collect();torch.cuda.empty_cache()
assert all(not r['model']['unhandled'] and not r['decision']['unhandled'] for r in results)
print('ALL_EXPANDED_COUNTS_CLASSIFIED',flush=True)
