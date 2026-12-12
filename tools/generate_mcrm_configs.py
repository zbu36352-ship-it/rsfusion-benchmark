import copy,json,sys
from pathlib import Path
import yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from rsbench_mechanism.catalog import validate_config
p=R/'reports/mechanism_setup/config_matrix.json';report=json.loads(p.read_text())
for dataset in ['pie','whu']:
 for seed in [2026,2027,2028]:
  src=R/f'configs/mechanism/swin_t/{dataset}/full/moba_cpia_dgfm_seed{seed}.yaml'
  original=yaml.safe_load(src.read_text())
  for kind in ['mcrm','mcrm_control']:
   cfg=copy.deepcopy(original);cfg.update(microbatch=8,accumulation_steps=2)
   if kind=='mcrm':
    cfg['loss_group']='mcrm';cfg['mechanism']['mcrm']=True;cfg['mechanism']['mcrm_options']={'ratio':.25,'strict_balanced_batch':True}
   validate_config(cfg)
   dest=R/f'configs/mechanism/swin_t/{dataset}/supplement/moba_{kind}_seed{seed}.yaml'
   dest.write_text(yaml.safe_dump(cfg,sort_keys=False))
   report['configs']=[x for x in report['configs'] if x['path']!=str(dest.relative_to(R))]
   report['configs'].append({'path':str(dest.relative_to(R)),'method':cfg['method'],'backbone':'swin_t','dataset':dataset,'seed':seed,'group':'full','task':'segmentation','recipe_status':cfg['recipe_status'],'variant':kind})
report['count']=len(report['configs']);p.write_text(json.dumps(report,indent=2));print('CONFIGS',report['count'])
