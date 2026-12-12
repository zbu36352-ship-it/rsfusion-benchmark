from pathlib import Path
import shutil,json,copy
import yaml
root=Path('/root/projects/rsfusion-benchmark')
backup=root/'artifacts/faithful_code_before_20261021'
backup.mkdir(parents=True,exist_ok=True)
def edit(relative,old,new):
 p=root/relative;before=p.read_text()
 if new in before:return
 if old not in before:raise RuntimeError('Missing exact integration anchor '+relative)
 dst=backup/relative;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(p,dst)
 p.write_text(before.replace(old,new,1))
edit('rsbench_mechanism/model.py','def build(config): return MechanismModel(config)',
'''def build(config):
    if config.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1':
        from rsbench_faithful import build as faithful_build
        return faithful_build(config)
    return MechanismModel(config)''')
edit('rsbench_mechanism/catalog.py','def validate_config(cfg):\n',
'''def validate_config(cfg):
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1':
        from rsbench_faithful.model import validate_config as faithful_validate
        faithful_validate(cfg)
        return Entry(cfg['method'], 'complete fusion transfer with disclosed interfaces', 'adapted', 'paper_specific', ('resnet18',), cfg['task'])
''')
edit('rsbench_mechanism/catalog.py',"    value={k:cfg.get(k) for k in keys}",
'''    value={k:cfg.get(k) for k in keys}
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1':
        value.update(protocol_version=cfg['protocol_version'], head=cfg['head'],
                     query_sampling=cfg.get('query_sampling'), mechanism=cfg.get('mechanism'))''')
edit('rsbench_mechanism/runtime.py',"for directory in ('rsbench_mechanism','rsbench','third_party_m'):",
     "for directory in ('rsbench_mechanism','rsbench_faithful','rsbench_m','rsbench','third_party_m'):")
edit('rsbench_mechanism/runtime.py',"    cli=ROOT/'tools/mechanism_benchmark.py'",
'''    faithful_cli=ROOT/'tools/faithful_benchmark.py'
    if faithful_cli.exists(): files[faithful_cli.relative_to(ROOT).as_posix()]=file_sha(faithful_cli)
    cli=ROOT/'tools/mechanism_benchmark.py' ''')
edit('rsbench_mechanism/runtime.py','    validate_config(cfg)\n',
'''    validate_config(cfg)
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1': return
''')
edit('rsbench_mechanism/runtime.py','def make_loader(cfg,split,epoch=0):\n',
'''def make_loader(cfg,split,epoch=0):
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1' and cfg['method']=='mft_patch_r18':
        from rsbench_faithful.data import make_loader as query_loader
        return query_loader(cfg,split,epoch)
''')
edit('rsbench_mechanism/runtime.py','def _prepare_training(cfg,pilot):\n',
'''def _prepare_training(cfg,pilot):
    if cfg.get('method')=='mft_sliding_r18':
        raise ValueError('Exact sliding MFT is inference only; train mft_patch_r18 then load its state_dict strictly into sliding model')
''')

configroot=root/'configs/faithful/resnet18/pie/full';configroot.mkdir(parents=True,exist_ok=True)
for method in ('cmf_full_r18','ftrans_full_r18','phf_full_r18','mft_patch_r18'):
 for seed in (2026,2027,2028):
  cfg=yaml.safe_load((root/'configs/mechanism/resnet18/pie/full/cmf_ms4_seed2026.yaml').read_text())
  cfg.update(method=method,seed=seed,protocol_version='FAITHFUL_FUSION_R18_V1',head='paper_specific',recipe_status='PILOT_REQUIRED')
  cfg['adaptation_status']='IMPLEMENTED_STRUCTURAL_TESTS_NOT_PUBLISHED_ACCURACY_REPRODUCTION'
  if method.startswith('ftrans'):
   cfg['mechanism']['fusion_initialization']='scratch'
   cfg['pretrained_resource_group']='ImageNet1K_ResNet18_only_fusion_scratch_explicit'
  if method.startswith('mft'):
   cfg.update(task='patch_classification',label_scope='sampled_query_centers',metric_scope='fixed_grid_query_centers_not_dense_all_pixels')
   cfg['query_sampling']={'train_queries_per_tile':4,'eval_stride':32,'padding':'replicate','split_context':'within_manifest_tile_only'}
   cfg['mechanism'].update(query_patch_size=256,query_chunk_size=4)
  (configroot/f'{method}_seed{seed}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
print('Runtime dispatch integrated; 12 explicit configs created; originals backed up:',backup)
