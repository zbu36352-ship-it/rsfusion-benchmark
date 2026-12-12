from pathlib import Path
import subprocess,os,json,time
root=Path('/root/projects/rsfusion-benchmark');out=root/'reports/faithful_r18_20261021'
env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
for method in ['cmf_full_r18','ftrans_full_r18','phf_full_r18','mft_patch_r18']:
 cmd=[str(root/'.venv/bin/python'),'tools/faithful_benchmark.py','--check','--config',f'configs/faithful/resnet18/pie/full/{method}_seed2026.yaml','--device','cuda','--real-batch','--backward','--output',str(out/f'{method}_real_batch.json')]
 start=time.time()
 with (out/f'{method}_check.log').open('w') as f:
  result=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:
  print(method,'FAILED', (out/f'{method}_check.log').read_text()[-4000:],flush=True)
  raise SystemExit(result.returncode)
 receipt=json.loads((out/f'{method}_real_batch.json').read_text())
 print(method,receipt['status'],receipt['output_shape'],'gradient_tensors',receipt['gradient_tensor_count'],'seconds',round(time.time()-start,2),flush=True)
