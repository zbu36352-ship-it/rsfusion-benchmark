from pathlib import Path
import sys,json,hashlib,copy
import yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from rsbench_mechanism.runtime import _prepare_training
METHODS=['cmx','asanet','sa_gate','pad_reg','cmf_ms4','phf_amf_iconvgru','rgb','sar','mean','concat']
rows=[]
for dataset in ['pie','whu']:
 for method in METHODS:
  for seed in [2026,2027,2028]:
   source=R/f'configs/mechanism/swin_t/{dataset}/full/{method}_seed{seed}.yaml'
   cfg=yaml.safe_load(source.read_text())
   cfg.update(recipe_status='LOCKED',recipe_lock_basis='USER_SELECTED_FIXED_COMMON_RECIPE_20261016',
       recipe_validation_status='REAL_BATCH_STRUCTURE_VERIFIED_NO_HYPERPARAMETER_SEARCH',
       hyperparameter_search_performed=False,selection_protocol='SELECTED10_SWINT_FIXED100_V1')
   assert cfg['backbone']=='swin_t' and cfg['epochs']==100 and cfg['microbatch']==2 and cfg['accumulation_steps']==8
   assert cfg['lr']==1e-4 and cfg['weight_decay']==.01
   assert cfg['loss_group']==('mechanism_regularized' if method=='pad_reg' else 'structure_ce')
   _prepare_training(cfg,False)
   dest=R/f'configs/mechanism_selected10/swin_t/{dataset}/{method}_seed{seed}.yaml'
   dest.parent.mkdir(parents=True,exist_ok=True)
   content=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False)
   if dest.exists() and dest.read_text()!=content:raise FileExistsError('Selected protocol already exists with different contents: '+str(dest))
   dest.write_text(content)
   rows.append({'dataset':dataset,'method':method,'seed':seed,'config':str(dest.relative_to(R)),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
report={'status':'COMMANDS_READY_TRAINING_NOT_STARTED','methods':METHODS,'datasets':['pie','whu'],'seeds':[2026,2027,2028],
 'jobs_per_dataset':30,'total_jobs':60,'backbone':'swin_t','epochs':100,'microbatch':2,'accumulation_steps':8,'effective_batch_size':16,
 'lr':1e-4,'weight_decay':.01,'recipe':'fixed common recipe, user-selected; no hyperparameter optimization or convergence claim',
 'pad':'pad_reg only; source amplitude regularizer retained','mamba_included':False,'jobs':rows}
d=R/'reports/mechanism_selected10';d.mkdir(exist_ok=True)
(d/'plan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='jobs'},ensure_ascii=False,indent=2))
