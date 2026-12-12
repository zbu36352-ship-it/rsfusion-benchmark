#!/usr/bin/env python3
"""Five single-modality baselines. Default/--plan never starts training.

--train defaults to a 1-epoch pilot then 100 formal epochs. --skip-pilot
records the explicit user waiver and trains 100 formal epochs directly. --resume
continues the saved phase from its last.pt. GPU execution shares the existing
cooperative queue lock. Existing experiments are not interrupted.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import yaml
from rsbench_unimodal_multiseed.adapter import install
from rsbench_unimodal_multiseed.model import validate_config
NAMES=('whu_rgb','whu_sar','potsdam_rgb','potsdam_ndsm','potsdam_nir')

def configs(seed=101):
    return {name:yaml.safe_load((ROOT/f'configs/unimodal_multiseed/{name}_seed{seed}_b16.yaml').read_text()) for name in NAMES}

def verify_rgb_equivalence():
    import csv
    a=yaml.safe_load((ROOT/'configs/potsdam_aamante.yaml').read_text())
    b=yaml.safe_load((ROOT/'configs/potsdam_rgb_nir.yaml').read_text())
    result={}
    for split in ('train','val','test'):
        with open(a['manifests'][split]) as f:x=list(csv.DictReader(f))
        with open(b['manifests'][split]) as f:y=list(csv.DictReader(f))
        project=lambda rows:[{k:v for k,v in r.items() if k!='sar'} for r in rows]
        if project(x)!=project(y):raise ValueError('Potsdam RGB/label/split/order differ: '+split)
        if not all(Path(r[k]).is_file() for r in x for k in ('opt','label')):
            raise FileNotFoundError('Shared Potsdam RGB/label missing')
        result[split]=len(x)
    for k in ('classes','label_map','protocol','train_crop','class_names'):
        if a[k]!=b[k]:raise ValueError('Potsdam RGB common settings differ: '+k)
    if a['normalization']['opt']!=b['normalization']['opt']:
        raise ValueError('Potsdam RGB normalization differs')
    return dict(reusable_rgb_baseline=True,same_physical_rgb_and_label_files=True,counts=result)

def skip_pilot_config(cfg):
    cfg=dict(cfg,recipe_status='USER_WAIVED_PILOT',pilot_waiver={
        'authorization':'explicit_user_request',
        'scope':'UNIMODAL_SEED101_104_BATCH16_V1',
        'reason':'User requested seed101,102,103,104 for five serial unimodal experiments with pilot skipped.'})
    for key in ('pilot_receipt','pilot_epochs'):cfg.pop(key,None)
    return cfg

def require_completed_queue(run_root):
    progress_path=run_root/'progress.json'
    if not progress_path.is_file():raise RuntimeError('Prior queue progress missing: '+str(progress_path))
    progress=json.loads(progress_path.read_text())
    if progress.get('status')!='COMPLETED':
        raise RuntimeError('Prior queue did not complete successfully; refusing to start: '+str(progress))

def plan(runtime,selected):
    records=[]
    for name,cfg in selected.items():
        validate_config(cfg)
        resources={**{p:cfg['split_sha256'][s] for s,p in cfg['manifests'].items()},
            cfg['backbone_checkpoint']['path']:cfg['backbone_checkpoint']['sha256'],
            cfg['data_fingerprint_manifest']:cfg['data_fingerprint_sha256']}
        for path,expected in resources.items():
            if runtime.file_sha(path)!=expected:raise ValueError('Pinned resource changed: '+path)
        records.append(dict(name=name,config=f"configs/unimodal_multiseed/{name}_seed{cfg['seed']}_b16.yaml",
            config_sha256=runtime.digest(cfg),seed=cfg['seed'],batch=16,epochs=100,pilot_epochs=0 if cfg.get('recipe_status')=='USER_WAIVED_PILOT' else 1))
    return dict(experiments=records,potsdam_rgb=verify_rgb_equivalence(),training_started=False)

def train_one(runtime,name,cfg,run_root,device,resume,skip_pilot=False):
    directory=run_root/name
    pilot=directory/'pilot'
    full=directory/'full'
    directory.mkdir(parents=True,exist_ok=True)
    if (full/'receipt.json').exists():
        receipt=json.loads((full/'receipt.json').read_text())
        if (resume and skip_pilot and receipt.get('status')=='COMPLETED'
                and receipt.get('epochs_completed')==100
                and receipt.get('config_sha256')==runtime.digest(cfg)
                and receipt.get('source_sha256')==runtime.source_lock()['sha256']
                and receipt.get('checkpoint_sha256')==runtime.file_sha(full/'best.pt')):
            print('SKIP verified completed experiment: '+name,flush=True)
            return
        raise ValueError('Existing receipt differs or --resume missing: '+str(full))
    pilot_receipt=pilot/'receipt.json'
    if resume and (full/'config.json').exists():
        saved=json.loads((full/'config.json').read_text())
        strip=lambda c:{k:v for k,v in c.items() if k not in {'recipe_status','pilot_receipt','pilot_epochs'}}
        if runtime.digest(strip(saved))!=runtime.digest(strip(cfg)):
            raise ValueError('Requested config differs from saved formal config')
        cfg=saved
        validate_config(cfg)
        runtime.train(cfg,device,full,resume=full/'last.pt',skip_pilot=skip_pilot)
        return
    if skip_pilot:
        runtime._prepare_training(cfg,pilot=False,skip_pilot=True)
        runtime.train(cfg,device,full,skip_pilot=True)
        return
    if pilot_receipt.exists():
        if not resume:raise ValueError('Existing pilot requires --resume')
    else:
        checkpoint=pilot/'last.pt' if resume and pilot.exists() else None
        if pilot.exists() and checkpoint is None:
            raise ValueError('Existing pilot directory requires --resume and last.pt')
        runtime.train(cfg,device,pilot,pilot=True,resume=checkpoint)
    formal=dict(cfg,recipe_status='LOCKED',pilot_receipt={
        'path':str(pilot_receipt.resolve()),'sha256':runtime.file_sha(pilot_receipt)})
    runtime.train(formal,device,full)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    for flag in ('plan','check','train'):group.add_argument('--'+flag,action='store_true')
    parser.add_argument('--experiment',choices=(*NAMES,'all'),default='all')
    parser.add_argument('--seed',type=int,choices=(101,102,103,104),default=101)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--skip-pilot',action='store_true',help='Explicit user waiver: no pilot; 100 formal epochs')
    parser.add_argument('--wait-for-run-root',type=Path,help='Require this prior queue to be COMPLETED after obtaining shared GPU lock')
    parser.add_argument('--run-root',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.resume and not args.train:parser.error('--resume requires --train')
    if args.wait_for_run_root and not args.train:parser.error('--wait-for-run-root requires --train')
    os.chdir(ROOT)
    torch.set_num_threads(2)
    runtime=install()
    if args.run_root is None:args.run_root=ROOT/f'runs/unimodal_seed{args.seed}_b16_no_pilot'
    all_configs=configs(args.seed)
    selected=all_configs if args.experiment=='all' else {args.experiment:all_configs[args.experiment]}
    if args.skip_pilot:selected={name:skip_pilot_config(cfg) for name,cfg in selected.items()}
    result=plan(runtime,selected)
    if args.check:
        device=torch.device(args.device)
        result['checks']={name:runtime.check(cfg,device,real_batch=True,backward=True) for name,cfg in selected.items()}
    elif args.train:
        device=torch.device(args.device)
        if device.type!='cuda' or not torch.cuda.is_available():parser.error('Formal training requires --device cuda')
        with (ROOT/'runs/.potsdam_seed100_serial.lock').open('a') as lock:
            print('Waiting for shared GPU queue lock.',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
            if args.wait_for_run_root:
                require_completed_queue(args.wait_for_run_root.resolve())
            print('Shared GPU queue lock acquired; prior queue completion verified.' if args.wait_for_run_root else 'Shared GPU queue lock acquired.',flush=True)
            for name,cfg in selected.items():
                print('Training '+name,flush=True)
                train_one(runtime,name,cfg,args.run_root.resolve(),device,args.resume,args.skip_pilot)
        result['training_started']=True
        result['status']='COMPLETED'
    if args.output:runtime.write_json(args.output,result)
    print(json.dumps(runtime.canonical(result),indent=2))

if __name__=='__main__':main()
