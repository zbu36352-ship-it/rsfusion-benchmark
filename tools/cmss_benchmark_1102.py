"""Explicit extra-budget CMSS100 pretraining or generate pinned finetuning config; never auto-runs."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,yaml
from rsbench_innovation.cmss_1102 import pretrain,prepare_finetune
from rsbench_innovation import runtime
p=argparse.ArgumentParser();action=p.add_mutually_exclusive_group(required=True);action.add_argument('--pretrain',action='store_true');action.add_argument('--prepare-finetune',action='store_true')
p.add_argument('--recipe',required=True);p.add_argument('--device',default='cuda');p.add_argument('--run-dir');p.add_argument('--resume');p.add_argument('--checkpoint');p.add_argument('--output')
a=p.parse_args();recipe_path=Path(a.recipe).resolve();recipe=yaml.safe_load(recipe_path.read_text());base=(recipe_path.parent/recipe['base_config']).resolve();cfg=yaml.safe_load(base.read_text());torch.set_num_threads(2)
if a.pretrain:
 if not a.run_dir:p.error('--run-dir required')
 pretrain(cfg,recipe,torch.device(a.device),a.run_dir,a.resume)
else:
 if not a.checkpoint or not a.output:p.error('--checkpoint and --output required')
 cfg=prepare_finetune(cfg,a.checkpoint);out=Path(a.output)
 if out.exists():raise ValueError('Output config already exists')
 out.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False));runtime.validate(cfg);print(out)
