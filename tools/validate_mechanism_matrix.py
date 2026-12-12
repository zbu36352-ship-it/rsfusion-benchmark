from pathlib import Path
import sys,json,gc,traceback,copy,time
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import torch,yaml
from rsbench_mechanism.model import build
from rsbench_mechanism.runtime import data_identity,make_loader,seed_all
from rsbench_mechanism.catalog import validate_config
from rsbench_mechanism.scan import scan_preflight

torch.set_num_threads(2)
DEST=R/'reports/mechanism_setup'
models=['mean','concat','rgb','sar','cmx','asanet','sa_gate','pad_struct','pad_reg','cmf_ms4','ftrans_sff_mba','phf_amf_iconvgru','m2_hm3e_glm','moba_cpia_dgfm','mf_mmadapter','mf_mmlora','mft_query']
records=[];data_cache={};batch_cache={}
for dataset in ['pie','whu']:
 c=yaml.safe_load((R/f'configs/mechanism/swin_t/{dataset}/full/mean_seed2026.yaml').read_text())
 print('DATA_IDENTITY',dataset,flush=True)
 data_cache[dataset]=data_identity(c)
 c['workers']=0
 batch_cache[dataset]=next(iter(make_loader(c,'train',0)))
 print('DATA_READY',dataset,flush=True)
for backbone,dataset,methods in [('swin_t','pie',models),('resnet18','pie',models[:12]+['mft_query']),('swin_t','whu',['mean','cmx','asanet','sa_gate','pad_struct','pad_reg','cmf_ms4','ftrans_sff_mba','phf_amf_iconvgru','m2_hm3e_glm','moba_cpia_dgfm','mf_mmadapter','mf_mmlora'])]:
 for method in methods:
  cfg=yaml.safe_load((R/f'configs/mechanism/{backbone}/{dataset}/full/{method}_seed2026.yaml').read_text())
  record={'method':method,'backbone':backbone,'dataset':dataset,'scope':'REAL_BATCH_AMP_CUDA_FORWARD_BACKWARD_ONLY','ranking_eligible':False,'precision':'autocastFP16+explicitFP32islands','batch':2,'crop':256}
  model=optimizer=logits=loss=a=b=target=scaler=None
  try:
   validate_config(cfg);seed_all(cfg['seed'])
   cpu_a,cpu_b,cpu_target,ids=batch_cache[dataset]
   target=cpu_target[:,cpu_target.shape[-2]//2,cpu_target.shape[-1]//2] if cfg['task']=='patch_classification' else cpu_target
   a,b,target=cpu_a.cuda(),cpu_b.cuda(),target.cuda()
   model=build(cfg).cuda().train()
   torch.cuda.reset_peak_memory_stats()
   optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=0)
   scaler=torch.amp.GradScaler('cuda',init_scale=128.)
   with torch.autocast('cuda',enabled=True):
    logits=model(a,b);loss=model.loss_from_logits(logits,target)
   assert torch.isfinite(loss)
   assert tuple(logits.argmax(1).shape)==tuple(target.shape)
   scaler.scale(loss).backward();scaler.unscale_(optimizer)
   grads=[p.grad for p in model.parameters() if p.grad is not None]
   assert grads and all(torch.isfinite(g).all().item() for g in grads)
   record.update(status='PASS',loss=float(loss.detach()),output_shape=list(logits.shape),finite_gradient_tensors=len(grads),params=sum(p.numel() for p in model.parameters()),trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,identity=model.identity,sample_ids=list(ids))
  except Exception as exc:
   record.update(status='FAIL',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
  print('CHECK',backbone,dataset,method,record['status'],record.get('error',''),flush=True)
  records.append(record)
  (DEST/'real_batch_matrix.json').write_text(json.dumps({'scope':'implementation validation only','data':data_cache,'records':records},ensure_ascii=False,indent=2))
  model=optimizer=logits=loss=a=b=target=scaler=None
  gc.collect();torch.cuda.empty_cache()
for method in ['mcf_mc_ss2d','msf_spatial','m3_crossscan']:
 p=scan_preflight(method,{})
 print('SCAN',method,'READY' if p['ready'] else 'BLOCKED',flush=True)
 (DEST/(method+'_preflight.json')).write_text(json.dumps(p,indent=2))
print('COMPLETE',sum(r['status']=='PASS' for r in records),'/',len(records),flush=True)
