from pathlib import Path
import hashlib,json,copy,sys,yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from rsbench_mechanism.catalog import CATALOG,validate_config
swin=R/'artifacts/backbones/swin_t-704ceda3.pth'
resnet=Path('/root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
weights={n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in [('swin_t',swin),('resnet18',resnet)]}
assert weights['swin_t']['sha256'].startswith('704ceda3')
assert weights['resnet18']['sha256'].startswith('f37072fd')
base={'pie':yaml.safe_load((R/'configs/nine_l3/pie/mean_seed2026.yaml').read_text()),'whu':yaml.safe_load((R/'configs/whu_main100.yaml').read_text())}
records=[]
for backbone in ['swin_t','resnet18']:
 for dataset,old in base.items():
  for method,spec in CATALOG.items():
   if backbone not in spec.backbone_support:continue
   groups=['full']+(['frozen'] if backbone=='swin_t' and method in ['mean','concat','m2_hm3e_glm','moba_cpia_dgfm','mf_mmadapter','mf_mmlora'] else [])
   for group in groups:
    for seed in [2026,2027,2028]:
     cfg=copy.deepcopy(old)
     for key in ['fusion_stages','feedback','batch_size','pretrained','freeze_encoder_bn','amp_init_scale','tuning_status']:cfg.pop(key,None)
     cfg.update(method=method,backbone=backbone,purpose='benchmark',task=spec.task,
       label_scope='patch_center' if spec.task=='patch_classification' else 'all_valid_pixels',
       backbone_checkpoint=weights[backbone],training_group=group,
       loss_group='mechanism_regularized' if method=='pad_reg' else 'structure_ce',
       seed=seed,init_seed=2026,epochs=100,microbatch=2,accumulation_steps=8,effective_batch_size=16,
       recipe_status='PILOT_REQUIRED',amp=True,amp_init_scale=1024.,persistent_workers=False,
       mechanism={'image_size':256},protocol_version='SHARED_BACKBONE_MECHANISM_V1',
       optimizer='AdamW',scheduler='poly0.9_per_successful_update',
       pretrained_resource_group='ImageNet1K_only',extra_external_encoder=False,
       metric_scope='dense_all_valid_pixels' if spec.task=='segmentation' else 'center_of_host_crop_patch')
     cfg['split_sha256']={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in cfg['manifests'].items()}
     if method=='moba_cpia_dgfm':cfg['mechanism']['code_variant']='released_dinov2_direct_prompt'
     if method=='cmx':cfg['mechanism']['fusion_heads']=[1,2,4,8]
     validate_config(cfg)
     dest=R/f'configs/mechanism/{backbone}/{dataset}/{group}/{method}_seed{seed}.yaml';dest.parent.mkdir(parents=True,exist_ok=True)
     dest.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
     records.append({'path':str(dest.relative_to(R)),'method':method,'backbone':backbone,'dataset':dataset,'seed':seed,'group':group,'task':spec.task,'recipe_status':cfg['recipe_status']})
# Matched patch baselines use the same common host and common classifier.
for backbone in ['swin_t','resnet18']:
 for dataset in ['pie','whu']:
  template=yaml.safe_load((R/f'configs/mechanism/{backbone}/{dataset}/full/mft_query_seed2026.yaml').read_text())
  for method in ['mean','concat']:
   for seed in [2026,2027,2028]:
    cfg=copy.deepcopy(template);cfg['method']=method;cfg['seed']=seed
    validate_config(cfg)
    dest=R/f'configs/mechanism/{backbone}/{dataset}/patch_controls/{method}_seed{seed}.yaml';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(yaml.safe_dump(cfg,sort_keys=False))
    records.append({'path':str(dest.relative_to(R)),'method':method,'backbone':backbone,'dataset':dataset,'seed':seed,'group':'full','task':cfg['task'],'recipe_status':cfg['recipe_status']})
# Separate TASC structure and Sobel loss toggles, no hidden combined full variant.
for dataset in ['pie','whu']:
 for seed in [2026,2027,2028]:
  original=yaml.safe_load((R/f'configs/mechanism/swin_t/{dataset}/full/m2_hm3e_glm_seed{seed}.yaml').read_text())
  for variant in ['tasc_forward','sobel_loss']:
   cfg=copy.deepcopy(original)
   if variant=='tasc_forward':cfg['mechanism']['tasc_forward']=True
   else:cfg['loss_group']='m2_sobel'
   validate_config(cfg)
   dest=R/f'configs/mechanism/swin_t/{dataset}/supplement/m2_{variant}_seed{seed}.yaml';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(yaml.safe_dump(cfg,sort_keys=False))
   records.append({'path':str(dest.relative_to(R)),'method':'m2_hm3e_glm','backbone':'swin_t','dataset':dataset,'seed':seed,'group':'full','task':cfg['task'],'recipe_status':cfg['recipe_status'],'variant':variant})
report={'status':'CODE_CONFIGURED_PILOT_REQUIRED_NOT_TRAINING_STARTED','backbone_checkpoints':weights,'count':len(records),'configs':records,'init_policy':'init_seed2026 fixed; training/data seeds2026/27/28','warning':'These are candidate matrices, not completed or optimized experiments; scan methods need genuine kernels.'}
(R/'reports/mechanism_setup/config_matrix.json').write_text(json.dumps(report,indent=2))
import subprocess
if (R/'tools/generate_mcrm_configs.py').is_file():subprocess.run([sys.executable,str(R/'tools/generate_mcrm_configs.py')],check=True)
print(json.dumps({'base_configs':len(records),'backbone_checkpoints':weights},indent=2))
