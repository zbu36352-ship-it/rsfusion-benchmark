from pathlib import Path
import ast,copy,json
import yaml
ROOT=Path('/root/projects/rsfusion-benchmark')
pkg=ROOT/'rsbench_faithful_v2';pkg.mkdir(exist_ok=True)
source=(ROOT/'rsbench_mechanism/runtime.py').read_text()
source=source.replace('from .catalog import validate_config','from .model import validate_config')
source=source.replace('from .catalog import comparison_signature','from .protocol import comparison_signature')
source=source.replace('from .backbone import ATTENTION_SOURCE_SHA256','from rsbench_mechanism.backbone import ATTENTION_SOURCE_SHA256')
source=source.replace("('rsbench_mechanism','rsbench_faithful','rsbench_m','rsbench','third_party_m')", "('rsbench_faithful_v2','rsbench_mechanism','rsbench_faithful','rsbench_m','rsbench','third_party_m')")
source=source.replace("    cli=ROOT/'tools/mechanism_benchmark.py'", "    v2_cli=ROOT/'tools/faithful_v2_benchmark.py'\n    if v2_cli.exists(): files[v2_cli.relative_to(ROOT).as_posix()]=file_sha(v2_cli)\n    cli=ROOT/'tools/mechanism_benchmark.py'")
tree=ast.parse(source)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_epoch')
lines=source.splitlines(keepends=True)
new=(ROOT/'tools/faithful_v2_train_epoch.py.txt').read_text()
source=''.join(lines[:node.lineno-1])+new+'\n\n'+''.join(lines[node.end_lineno:])
source=source.replace("'scope':'TRAINED_SHARED_BACKBONE_BENCHMARK'", "'scope':'TRAINED_SHARED_BACKBONE_BENCHMARK'")
ast.parse(source);(pkg/'runtime.py').write_text(source)
cli=(ROOT/'tools/faithful_benchmark.py').read_text().replace('from rsbench_mechanism import runtime','from rsbench_faithful_v2 import runtime').replace('from rsbench_faithful.model import','from rsbench_faithful_v2.model import')
cli=cli.replace('standard dual ResNet18.','standard dual ResNet18 with complete native supervision.')
(ROOT/'tools/faithful_v2_benchmark.py').write_text(cli)
out=ROOT/'configs/faithful_v2/resnet18/pie/full';out.mkdir(parents=True,exist_ok=True)
for method in ['pad_full_r18','pad_paperloss_r18','asanet_full_r18','cmx_full_r18','esanet_full_r18','sagate_full_r18']:
 for seed in [2026,2027,2028]:
  cfg=yaml.safe_load((ROOT/'configs/faithful/resnet18/pie/full/phf_full_r18_seed2026.yaml').read_text())
  cfg.update(method=method,seed=seed,protocol_version='FAITHFUL_FUSION_R18_V2',head='paper_specific')
  cfg['mechanism']={'image_size':256}
  cfg['loss_group']='paper_aux_ce'
  if method.startswith('pad_'):
   cfg['loss_group']='paper_aux_amplitude'
   cfg['mechanism']['penalty_policy']='release_stage_sum' if method=='pad_full_r18' else 'paper_scale_weighted_frobenius'
   if method=='pad_paperloss_r18':cfg['recipe_status']='PAPER_LOSS_MAGNITUDE_PILOT_REQUIRED'
  if method=='cmx_full_r18':cfg['loss_group']='structure_ce'
  if method=='esanet_full_r18':
   cfg['loss_group']='paper_multiscale_ce';cfg['class_weight_policy']='uniform_explicit_adaptation'
   cfg['class_weights']=[1.]*cfg['classes']
  cfg['pretrained_resource_group']='ImageNet1K_ResNet18_only_fusion_and_heads_scratch_explicit'
  cfg['adaptation_status']='IMPLEMENTED_COMPLETE_FUSION_GRAPH_NOT_PUBLISHED_ACCURACY_REPRODUCTION'
  (out/f'{method}_seed{seed}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
print('New V2 runtime, CLI, eighteen explicit configs created. Existing V1 files untouched.')
