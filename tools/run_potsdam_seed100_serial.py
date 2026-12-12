"""Two explicit serial groups (seven plus eight), full100 without pilot.

--plan only checks recipes. Execution uses a shared process lock so the two
groups cannot train concurrently. Failures stop the current group.
"""
import argparse
import copy
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from rsbench_innovation import runtime
from rsbench_innovation.model import validate_config
from rsbench_innovation.protocol import comparison_signature

GROUPS={
 1:['concat','esanet_se','cmx','asanet','pad','sagate','cmfnet'],
 2:['mfnet','m2dino','mobanet','multisenseseg','refnet','mcanet','whfnet','mambadiffusion'],
}
DATA_KEYS={'dataset','classes','class_names','label_map','normalization','protocol','manifests',
 'data_fingerprint_manifest','data_fingerprint_sha256','split_sha256','experiment_cohort',
 'dataset_repository','dataset_revision','auxiliary_modality','metric_scope','preparation_report','recipe_status'}
POTSDAM=ROOT/'configs/innovation/resnet18/potsdam/full'
WHU=ROOT/'configs/innovation/resnet18/whu/full'


def make_plan(group):
    ids=[name+'_r18_fpn64' for names in GROUPS.values() for name in names]
    assert len(ids)==len(set(ids))==15
    assert 'beyond_rgb_virtual_r18_fpn64' not in ids
    assert 'ftransunet_r18_fpn64' not in ids
    signature=None;items=[]
    for name in GROUPS[group]:
        method=name+'_r18_fpn64'
        path=POTSDAM/f'{method}_seed100.yaml'
        cfg=yaml.safe_load(path.read_text())
        whu=yaml.safe_load((WHU/path.name).read_text())
        validate_config(cfg)
        ca,cw=runtime.canonical(cfg),runtime.canonical(whu)
        differences={k:[cw.get(k),ca.get(k)] for k in cw.keys()|ca.keys() if cw.get(k)!=ca.get(k) and k not in DATA_KEYS}
        if differences:raise ValueError({'method':method,'unexpected_whu_recipe_changes':differences})
        assert cfg['method']==method and cfg['seed']==cfg['init_seed']==100
        assert cfg['microbatch']==16 and cfg['accumulation_steps']==1 and cfg['effective_batch_size']==16
        cfg=copy.deepcopy(cfg)
        cfg['recipe_status']='USER_WAIVED_PILOT'
        cfg['pilot_waiver']={'authorization':'explicit_user_request','reason':'User explicitly requested Potsdam seed100 methods in two serial groups without pilot.','scope':'POTSDAM_AAMANTE_INNOVATION_BATCH16_V1'}
        assert runtime._prepare_training(cfg,pilot=False,skip_pilot=True)==100
        current=comparison_signature(cfg)
        if signature is None:signature=current
        assert current==signature,'Methods differ in shared comparison conditions'
        items.append({'method':method,'config':cfg,'source_config':str(path)})
    return items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',type=int,choices=[1,2],required=True)
    p.add_argument('--plan',action='store_true')
    args=p.parse_args()
    items=make_plan(args.group)
    plan={'group':args.group,'methods':[x['method'] for x in items],
      'seed':100,'epochs_per_method':100,'actual_batch':16,'pilot':False,
      'hyperparameters_match_corresponding_whu_yaml':True,
      'post_training':'held-out test + GFLOPs + AMP256 batch1 timing warmup20/repeats100',
      'excluded_methods':['beyond_rgb_virtual_r18_fpn64','ftransunet_r18_fpn64']}
    if args.plan:
        print(json.dumps(plan,indent=2));return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    lock_path=ROOT/'runs'/'.potsdam_seed100_serial.lock'
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a+') as lock:
        print('Waiting for the shared Potsdam serial-run lock...',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        run=ROOT/'runs'/f'potsdam_seed100_group{args.group}_full100_no_pilot_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
        run.mkdir(exist_ok=False)
        for folder in ('configs','logs','full','efficiency'):(run/folder).mkdir()
        runtime.write_json(run/'plan.json',plan)
        print(f'Outputs: {run}',flush=True)
        env=os.environ.copy()
        env['PYTHONUNBUFFERED']='1'
        env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
        cli=[sys.executable,str(ROOT/'tools/innovation_benchmark.py')]
        summaries=[]
        def invoke(arguments,logfile):
            with logfile.open('w') as stream:
                proc=subprocess.Popen(cli+arguments,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                for line in proc.stdout:
                    print(line,end='',flush=True);stream.write(line);stream.flush()
                if proc.wait()!=0:raise RuntimeError(f'Run stopped. See {logfile}')
        for index,item in enumerate(items,1):
            method=item['method'];cfg=item['config']
            path=run/'configs'/f'{method}_seed100.yaml'
            path.write_text(yaml.safe_dump(cfg,sort_keys=False))
            directory=run/'full'/method
            runtime.write_json(run/'progress.json',{'status':'RUNNING','group':args.group,'index':index,'method':method,'completed':summaries})
            print(f'[{index}/{len(items)}] {method}: full100, pilot skipped by explicit user request',flush=True)
            try:
                invoke(['--train','--skip-pilot','--device','cuda','--config',str(path),'--run-dir',str(directory)],run/'logs'/f'{method}_train.log')
                receipt=json.loads((directory/'receipt.json').read_text())
                assert receipt['status']=='COMPLETED' and receipt['epochs_completed']==100 and receipt['pilot_waived']
                invoke(['--profile','--device','cuda','--config',str(path),'--checkpoint',str(directory/'best.pt'),'--receipt',str(directory/'receipt.json'),'--size','256','--output',str(run/'efficiency'/f'{method}_amp256.json')],run/'logs'/f'{method}_profile.log')
                summaries.append({'method':method,'receipt':str(directory/'receipt.json'),'test_metrics':str(directory/'test_metrics.json'),'efficiency':str(run/'efficiency'/f'{method}_amp256.json')})
            except Exception as exc:
                runtime.write_json(run/'progress.json',{'status':'FAILED','method':method,'error':str(exc),'completed':summaries})
                raise
        runtime.write_json(run/'progress.json',{'status':'COMPLETED','group':args.group,'completed':summaries})
        print(f'Completed group {args.group}: {run}',flush=True)


if __name__=='__main__':main()
