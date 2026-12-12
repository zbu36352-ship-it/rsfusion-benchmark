from pathlib import Path
import yaml
root=Path('/root/projects/rsfusion-benchmark')
p=root/'rsbench_faithful/model.py';s=p.read_text()
s=s.replace("if set(q)!={'train_queries_per_tile','eval_stride','padding','split_context'}:","if set(q)-{'train_queries_per_tile','eval_stride','padding','split_context','train_policy'} or not {'train_queries_per_tile','eval_stride','padding','split_context'}.issubset(q):")
s=s.replace("        if q['padding']!='replicate'", "        if q.get('train_policy','uniform_valid_pixels_with_replacement')!='uniform_valid_pixels_with_replacement':\n            raise ValueError('Unimplemented query training policy')\n        if q['padding']!='replicate'")
s=s.replace("'adaptation':self.fusion.metadata,'scope':", "'query_sampling':({**config.get('query_sampling',{}),'train_policy':'uniform_valid_pixels_with_replacement','augmentation':'paired_full_tile_flips_then_query','class_balance_guaranteed':False} if self.method=='mft_patch_r18' else None),\n            'adaptation':self.fusion.metadata,'scope':")
p.write_text(s)
p=root/'rsbench_mechanism/catalog.py';s=p.read_text()
s=s.replace("    value['augmentation']='paired_crop_hflip_vflip_per_sample_epoch_seed_v1'", "    value['augmentation']='paired_crop_hflip_vflip_per_sample_epoch_seed_v1'\n    if cfg.get('protocol_version')=='FAITHFUL_FUSION_R18_V1' and cfg['method']=='mft_patch_r18':\n        value['augmentation']='paired_full_tile_hflip_vflip_then_query_v1'")
p.write_text(s)
for p in (root/'configs/faithful/resnet18/pie/full').glob('mft*.yaml'):
 c=yaml.safe_load(p.read_text());c['query_sampling']['train_policy']='uniform_valid_pixels_with_replacement';p.write_text(yaml.safe_dump(c,sort_keys=False))
print('Registered actual MFT sampling and augmentation without class-balance claims')
