import json,subprocess,sys,time,os
from pathlib import Path
root=Path(__file__).resolve().parents[1];report=root/'reports/sigma_1031';report.mkdir(exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
results=[]
for dataset in ('whu','potsdam'):
    start=time.time();print('Sigma real batch16:',dataset,flush=True)
    with (report/(dataset+'_cpu.log')).open('w') as log:
        code=subprocess.run([sys.executable,'-B','-u',str(root/'tools/verify_five_1031.py'),'sigma',dataset,'cpu'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    results.append(dict(dataset=dataset,returncode=code,elapsed_s=time.time()-start));(report/'cpu_updates.json').write_text(json.dumps(results,indent=2))
    if code:raise SystemExit(code)
print('Both Sigma actual batch16 checks PASS',flush=True)
