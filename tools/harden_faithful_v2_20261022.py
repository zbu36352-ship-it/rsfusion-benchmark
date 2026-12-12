from pathlib import Path
import yaml
root=Path('/root/projects/rsfusion-benchmark')
p=root/'rsbench_faithful_v2/model.py';s=p.read_text()
s=s.replace("    if cfg.get('seed',2026) not in (2026,2027,2028):", "    if isinstance(cfg.get('classes'),bool) or not isinstance(cfg.get('classes'),int) or cfg['classes']<1:raise ValueError('classes must be positive integer')\n    if cfg.get('train_tail_policy','drop_last')!='drop_last':raise ValueError('Explicit drop_last tail policy required for native pooled normalization')\n    if int(cfg.get('microbatch',2))<2:raise ValueError('Native pooled normalization training needs microbatch>=2; accumulation is not a replacement')\n    if cfg.get('seed',2026) not in (2026,2027,2028):")
s=s.replace("    if cfg['method'].startswith('pad_'):allowed.add('penalty_policy')", "    if cfg['method'].startswith('pad_'):allowed.add('penalty_policy')\n    if cfg['method'] in {'esanet_full_r18','sagate_full_r18'}:allowed|={'fusion_initialization','fusion_checkpoint'}")
s=s.replace("    size=int(options.get('image_size',256))", "    if isinstance(options.get('image_size',256),bool) or not isinstance(options.get('image_size',256),int):raise ValueError('image_size must be integer')\n    size=int(options.get('image_size',256))")
s=s.replace("            if r.get('class_weights')!=w or r.get('label_scope')!='training_manifest_only':raise ValueError('Class weight provenance mismatch')", "            if r.get('class_weights')!=w or r.get('label_scope')!='training_manifest_only':raise ValueError('Class weight provenance mismatch')\n            manifest=Path(cfg.get('manifests',{}).get('train',''))\n            if not manifest.is_file() or r.get('train_manifest_sha256')!=hashlib.sha256(manifest.read_bytes()).hexdigest() or r.get('data_fingerprint_sha256')!=cfg.get('data_fingerprint_sha256'):\n                raise ValueError('Class weight receipt belongs to another split/data fingerprint')")
p.write_text(s)
p=root/'rsbench_faithful_v2/runtime.py';s=p.read_text()
s=s.replace('shuffle=train,num_workers=int(cfg.get(\'workers\',0)),drop_last=False,generator=generator,', 'shuffle=train,num_workers=int(cfg.get(\'workers\',0)),drop_last=train,generator=generator,')
s=s.replace("'preprocessing_sha256':digest({k:cfg.get(k) for k in ('normalization','label_map','train_crop','opt_channels','sar_channels','classes','task','label_scope')})", "'preprocessing_sha256':digest({k:cfg.get(k) for k in ('normalization','label_map','train_crop','opt_channels','sar_channels','classes','task','label_scope','train_tail_policy','class_weight_policy','class_weights')})")
p.write_text(s)
for p in (root/'configs/faithful_v2/resnet18/pie/full').glob('*.yaml'):
 cfg=yaml.safe_load(p.read_text());cfg['train_tail_policy']='drop_last'
 if cfg['method'] in {'esanet_full_r18','sagate_full_r18'}:cfg['mechanism']['fusion_initialization']='scratch'
 p.write_text(yaml.safe_dump(cfg,sort_keys=False))
print('Explicit native BN tail policy and strict image/context/weight provenance guards installed in V2 only')
