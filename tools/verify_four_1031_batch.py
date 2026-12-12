import os,subprocess,sys,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
report=root/'reports/four_1031';report.mkdir(exist_ok=True)
results=[]
with (report/'cpu_verification.log').open('w') as log:
    for dataset in ('whu','potsdam'):
        for method in ('taffn','mrfs','miefnet','cfformer'):
            start=time.time();print('Checking',dataset,method,flush=True)
            rc=subprocess.run([sys.executable,'-B','-u',str(root/'tools/verify_five_1031.py'),method,dataset,'cpu'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            results.append(dict(method=method,dataset=dataset,returncode=rc,elapsed_s=time.time()-start))
            (report/'cpu_checks.json').write_text(json.dumps(results,indent=2))
            if rc:raise SystemExit(rc)
print('PASS: all eight real-data B16 single-update checks',flush=True)
