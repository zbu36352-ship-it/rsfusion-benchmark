from pathlib import Path
import json,hashlib,re,shutil
root=Path('/root/projects/rsfusion-benchmark')
out=root/'reports/faithful_r18_20261021'
from rsbench_mechanism.runtime import source_lock
lock=source_lock()
records={}
for method in ['cmf_full_r18','ftrans_full_r18','phf_full_r18','mft_patch_r18']:
 r=json.loads((out/f'{method}_real_batch.json').read_text());a=json.loads((out/f'{method}_amp_step.json').read_text())
 assert r['status']=='PASS' and r['gradient_tensor_count']>0
 assert r['source_sha256']==lock['sha256']==a['source_sha256'],'Stale receipt'
 assert a['optimizer_steps']==1 and a['amp_skipped_updates']==0
 records[method]={'shape':r['output_shape'],'params':r['params'],'gradient_tensor_count':r['gradient_tensor_count'],
                  'real_batch_loss':r['loss'],'real_data_verified':r['data'] is not None,
                  'amp_optimizer_steps':a['optimizer_steps'],'amp_skipped_updates':a['amp_skipped_updates']}
files=[]
for pattern in ['rsbench_faithful/*.py','tests_faithful/*.py','configs/faithful/resnet18/pie/full/*.yaml']:
 files.extend(root.glob(pattern))
files.extend(root/p for p in ['rsbench_mechanism/model.py','rsbench_mechanism/catalog.py','rsbench_mechanism/runtime.py','tools/faithful_benchmark.py'])
changes={str(p.relative_to(root)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
for relative,record in changes.items():
 old=root/'artifacts/faithful_code_before_20261021'/relative
 if old.is_file():record['before_sha256']=hashlib.sha256(old.read_bytes()).hexdigest()
log=(out/'pytest_final.log').read_text()
assert '78 passed' in log
summary={'protocol':'FAITHFUL_FUSION_R18_V1','test_result':'78 passed; one pre-existing timm FutureWarning',
         'source_sha256':lock['sha256'],'methods':records,'changes':changes,
         'dense_mft':'implemented exact independent raw-patch sliding inference; state_dict strictly shared with patch model',
         'not_verified':['published accuracy','100-epoch stability','FTrans original fusion NPZ availability','full8-microbatch accumulation window for these new graphs'],
         'ftrans_initialization':'pinned ImageNet1K ResNet18 + explicitly scratch fusion; native NPZ loader numerically mapped using synthetic weights',
         'no_long_training_started':True,'old_method_ids_preserved':True}
(out/'implementation_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
(out/'source_lock.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False))
readme=root/'README.md';s=readme.read_text()
if 'FAITHFUL_FUSION_R18_V1' not in s:
 backup=root/'artifacts/faithful_code_before_20261021/README.md'
 if not backup.exists():shutil.copy2(readme,backup)
 s+='\n\n## 完整融合适配版本 FAITHFUL_FUSION_R18_V1\n\n标准双流 ResNet18 上的 CMFNet、FTransUNet、PHFNet、MFT 完整融合移植，使用论文各自读出而非额外统一 FPN。入口为 `tools/faithful_benchmark.py`，配置位于 `configs/faithful/resnet18/pie/full/`。结构、不能原样兼容的部分、预训练状态和验证证据见 [实现记录](reports/faithful_r18_20261021/IMPLEMENTATION.md)。新方法单独命名；旧方法结果保留。\n'
 readme.write_text(s)
for name in ['_check.log','phf_check.log','phf_real_batch.json']:
 p=out/name
 if p.is_file():p.unlink()
print(json.dumps({'status':'COMPLETE_CODE_AND_STRUCTURAL_CHECKS','tests':78,'methods':records,'source_hash_matches_all_receipts':True},ensure_ascii=False))
