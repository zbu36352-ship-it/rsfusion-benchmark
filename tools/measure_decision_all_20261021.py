import subprocess,sys,json,time
from pathlib import Path
root=Path('/root/projects/rsfusion-benchmark');out=root/'reports/decision_efficiency_20261021';out.mkdir(exist_ok=True)
for method in ['efn','df_fcn']:
 for seed in [2026,2027,2028]:
  run=root/'runs/pie_decision_resnet18_v1'/f'{method}_seed{seed}'
  for amp in [False,True]:
   target=out/f'{method}_seed{seed}_{"amp" if amp else "fp32"}.json'
   if target.exists():continue
   cmd=[str(root/'.venv/bin/python'),'-u','tools/decision_benchmark.py','--efficiency','--device','cuda','--config',str(root/'configs/decision_resnet18/pie'/f'{method}_seed{seed}.yaml'),'--checkpoint',str(run/'best.pt'),'--output',str(target),'--size','256','--batch','1','--warmup','20','--repeats','100']+(['--amp'] if amp else [])
   print('MEASURING',target.name,flush=True)
   subprocess.run(cmd,cwd=root,check=True)
   data=json.loads(target.read_text());print('DONE',target.name,'FPS',data['images_per_second'],'peakMiB',data['model']['peak_allocated_MiB'],flush=True)
print('ALL_12_MEASUREMENTS_COMPLETE',flush=True)
