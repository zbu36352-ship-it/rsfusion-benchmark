"""WSL V2 queue. Default is a pilot; starting 100epoch fixed-budget runs is explicit."""
import argparse,datetime,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from rsbench_mechanism_v2.runtime import source_lock,write_json,_prepare_training


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['pie','whu'],required=True)
    p.add_argument('--backbone',choices=['swin_t','resnet18'],default='swin_t')
    p.add_argument('--mode',choices=['pilot','train'],default='pilot')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,choices=[2026,2027,2028],default=[2026,2027,2028])
    p.add_argument('--fixed-recipe',action='store_true',help='Explicitly freeze the common 100epoch recipe; does not claim tuned/converged')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--run-root',type=Path)
    a=p.parse_args()
    if a.mode=='train' and not a.fixed_recipe:p.error('--mode train requires --fixed-recipe to distinguish fixed-budget comparison from validated optimization')
    if a.mode=='pilot' and a.fixed_recipe:p.error('--fixed-recipe applies only to train')
    os.chdir(ROOT)
    plan=json.loads((ROOT/'reports/mechanism_v2/plan.json').read_text())
    cases=a.cases or plan['main_ce_methods']
    valid={j['case'] for j in plan['jobs']}
    if set(cases)-valid:p.error('Unknown experiment case: '+','.join(set(cases)-valid))
    jobs=[j for j in plan['jobs'] if j['backbone']==a.backbone and j['dataset']==a.dataset and j['seed'] in a.seeds and j['case'] in cases]
    if len(jobs)!=len(set(cases))*len(set(a.seeds)):p.error('Incomplete experiment plan selection')
    root=a.run_root or ROOT/'runs'/('mechanism_v2_'+a.mode+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not root.is_absolute():root=ROOT/root
    # Validate every selected config before creating output files.
    configs=[]
    for j in jobs:
        src=ROOT/j['config']
        if hashlib.sha256(src.read_bytes()).hexdigest()!=j['sha256']:raise ValueError('Prepared config changed: '+str(src))
        cfg=yaml.safe_load(src.read_text())
        if a.mode=='train':
            cfg.update(recipe_status='LOCKED',recipe_lock_basis='EXPLICIT_FIXED_BUDGET_V2_QUEUE',
                       recipe_validation_status='FIXED_RECIPE_NOT_HYPERPARAMETER_OPTIMIZED')
        _prepare_training(cfg,a.mode=='pilot');configs.append(cfg)
    if a.dry_run:
        print(json.dumps(dict(mode=a.mode,backbone=a.backbone,dataset=a.dataset,cases=cases,seeds=a.seeds,
            jobs=len(jobs),run_root=str(root),fixed_recipe=a.fixed_recipe,training_started=False),indent=2))
        return 0
    if root.exists():raise FileExistsError('Use a new run root; unfinished runs require explicit checkpoint resume: '+str(root))
    # Use the V1 queue lock too, preventing the two supplied queues from competing.
    lock_path=ROOT/'runs/.mechanism_selected10_gpu.lock';lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a') as gpu_lock:
        fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=source_lock();root.mkdir(parents=True)
        write_json(root/'queue_identity.json',dict(source=source,selected_jobs=jobs,mode=a.mode,fixed_recipe=a.fixed_recipe))
        status=[]
        for j,cfg in zip(jobs,configs):
            if source_lock()!=source:raise ValueError('Queue source changed; refusing mixed-code jobs')
            name=f"{j['case']}_seed{j['seed']}"
            frozen=root/'configs'/f'{name}.yaml';frozen.parent.mkdir(exist_ok=True)
            frozen.write_text(yaml.safe_dump(cfg,sort_keys=False))
            cmd=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'tools/mechanism_benchmark_v2.py'),
                 '--train','--device','cuda','--config',str(frozen),'--run-dir',str(root/name)]
            if a.mode=='pilot':cmd.append('--pilot')
            log=root/f'{name}.log';print('START',name,flush=True)
            with log.open('w') as output:result=subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT)
            status.append(dict(case=j['case'],seed=j['seed'],exit_code=result.returncode,log=str(log)))
            write_json(root/'queue_status.json',status)
            print('PASS' if result.returncode==0 else 'FAILED',name,flush=True)
        return 1 if any(r['exit_code'] for r in status) else 0


if __name__=='__main__':raise SystemExit(main())
