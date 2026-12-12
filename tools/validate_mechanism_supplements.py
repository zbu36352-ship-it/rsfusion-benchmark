from pathlib import Path
import sys,yaml,torch,json,gc
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from rsbench_mechanism.model import build
from rsbench_mechanism.runtime import make_loader,seed_all
from rsbench.data import PairedDataset

torch.set_num_threads(2);reports=[]
cases=[('mcrm', 'supplement/moba_mcrm_seed2026.yaml'),('mcrm_control','supplement/moba_mcrm_control_seed2026.yaml'),('tasc','supplement/m2_tasc_forward_seed2026.yaml'),('sobel','supplement/m2_sobel_loss_seed2026.yaml')]+[(m+'_frozen','frozen/'+m+'_seed2026.yaml') for m in ['m2_hm3e_glm','moba_cpia_dgfm','mf_mmadapter','mf_mmlora']]
for label,file in cases:
 cfg=yaml.safe_load((R/'configs/mechanism/swin_t/pie'/file).read_text());cfg['workers']=0
 model=optimizer=logits=loss=a=b=y=scaler=None
 rec={'case':label,'scope':'REAL_PIE_AMP_CUDA_SUPPLEMENT_CHECK','ranking_eligible':False}
 try:
  seed_all(2026);a,b,y,ids=next(iter(make_loader(cfg,'train',0)));a,b,y=a.cuda(),b.cuda(),y.cuda()
  model=build(cfg).cuda().train();optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=0)
  scaler=torch.amp.GradScaler('cuda',init_scale=128.)
  with torch.autocast('cuda'):
   logits=model(a,b);loss=model.loss_from_logits(logits,y)
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer)
  grads=[p.grad for p in model.parameters() if p.grad is not None]
  assert grads and all(torch.isfinite(g).all() for g in grads)
  if cfg['training_group']=='frozen':assert all(p.grad is None for p in model.base_encoders().parameters())
  rec.update(status='PASS',batch=len(y),output_shape=list(logits.shape),finite_gradient_tensors=len(grads),loss=float(loss.detach()))
 except Exception as exc:rec.update(status='FAIL',error=repr(exc))
 print(label,rec['status'],rec.get('error',''),flush=True);reports.append(rec)
 model=optimizer=logits=loss=a=b=y=scaler=None;gc.collect();torch.cuda.empty_cache()
cfg=yaml.safe_load((R/'configs/mechanism/swin_t/whu/full/mean_seed2026.yaml').read_text())
a,b,y,_=PairedDataset(cfg['manifests']['val'],cfg,train=False)[0];a,b=a[None].cuda(),b[None].cuda()
for method in ['cmx','asanet','pad_struct','cmf_ms4','ftrans_sff_mba','phf_amf_iconvgru','m2_hm3e_glm','moba_cpia_dgfm','mf_mmadapter','mf_mmlora']:
 cfg=yaml.safe_load((R/f'configs/mechanism/swin_t/whu/full/{method}_seed2026.yaml').read_text())
 model=logits=None;rec={'case':method+'_512','scope':'REAL_WHU512_AMP_CUDA_EVAL_SHAPE_CHECK','ranking_eligible':False}
 try:
  model=build(cfg).cuda().eval()
  with torch.inference_mode(),torch.autocast('cuda'):logits=model(a,b)
  assert logits.shape==(1,7,*y.shape) and torch.isfinite(logits).all()
  rec.update(status='PASS',output_shape=list(logits.shape))
 except Exception as exc:rec.update(status='FAIL',error=repr(exc))
 print(rec['case'],rec['status'],rec.get('error',''),flush=True);reports.append(rec)
 model=logits=None;gc.collect();torch.cuda.empty_cache()
(R/'reports/mechanism_setup/supplement_and_512_checks.json').write_text(json.dumps(reports,indent=2))
print('COMPLETE',sum(x['status']=='PASS' for x in reports),'/',len(reports),flush=True)
