import sys,json,subprocess,os
from pathlib import Path
root=Path('/root/projects/rsfusion-benchmark');out=root/'reports/faithful_r18_20261021'
if len(sys.argv)==1:
 for method in ['cmf_full_r18','ftrans_full_r18','phf_full_r18','mft_patch_r18']:
  with (out/f'{method}_amp.log').open('w') as f:
   r=subprocess.run([str(root/'.venv/bin/python'),__file__,method],cwd=root,env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'},stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:
   print((out/f'{method}_amp.log').read_text()[-3500:],flush=True);raise SystemExit(r.returncode)
  data=json.loads((out/f'{method}_amp_step.json').read_text())
  print(method,'AMP AdamW steps',data['optimizer_steps'],'skipped',data['amp_skipped_updates'],flush=True)
else:
 import torch,yaml
 from rsbench_mechanism import runtime
 from rsbench_faithful import build
 method=sys.argv[1];cfg=yaml.safe_load((root/f'configs/faithful/resnet18/pie/full/{method}_seed2026.yaml').read_text())
 runtime.seed_all(cfg['seed']);model=build(cfg).cuda()
 loader=runtime.make_loader(cfg,'train',0);batch=next(iter(loader))
 optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
 scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale'])
 before=model.encoders.opt.stem[0].weight.detach().clone()
 stats=runtime.train_epoch(cfg,model,[batch],optimizer,scaler=scaler)
 assert stats['optimizer_steps']==1 and stats['amp_skipped_updates']==0,stats
 assert not torch.equal(before,model.encoders.opt.stem[0].weight),'Host did not update'
 assert all(torch.isfinite(p).all() for p in model.parameters())
 stats.update(scope='ONE_REAL_MICROBATCH_OPTIMIZER_SMOKE_NOT_ACCURACY',ranking_eligible=False,
              amp=True,optimizer='AdamW',config_sha256=runtime.digest(cfg),source_sha256=runtime.source_lock()['sha256'],
              samples_used=len(batch[0]),gradient_accumulation_scope='partial final window; full 8-microbatch window not exercised',
              full_training_performed=False)
 runtime.write_json(out/f'{method}_amp_step.json',stats)
