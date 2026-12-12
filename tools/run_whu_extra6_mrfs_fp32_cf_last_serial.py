"""WHU remaining seven-method serial experiment; preserves the historical Sigma run. --plan never starts training.
Wait for the reviewed package installation, then run pilot1 + full100 + profile.
"""
import argparse
import copy
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
STAGE=Path('/root/projects/rsfusion-five-20261031')
STATUS=ROOT/'reports/five_1031_integration/status.json'
NAMES=('mrfs','miefnet','asd','ddhrnet','dcifnet','cfformer')


def installation():
    try:return json.loads(STATUS.read_text())
    except FileNotFoundError:return {'status':'STATUS_FILE_MISSING','main_directory_installed':False}


def wait_installation():
    last=None
    while True:
        state=installation();status=state.get('status','UNKNOWN')
        if status=='INSTALLED' and state.get('main_directory_installed') and state.get('gpu_amp_verified'):return
        if status not in {'WAITING_EXISTING_TRAINING','GPU_CHECK_RUNNING'}:
            raise RuntimeError('Installation is not ready: '+str(state)+'. Check '+str(STATUS))
        if status!=last:
            print('Waiting for existing training/package verification: '+status,flush=True);last=status
        time.sleep(30)


def load_items(root,cfformer_amp_init_scale=None):
    import yaml
    sys.path.insert(0,str(root))
    from rsbench_innovation.model import validate_config
    from rsbench_innovation.protocol import comparison_signature
    items=[];signature=None
    for name in NAMES:
        method=name+'_r18_fpn64';path=root/f'configs/innovation/resnet18/whu/full/{method}_seed100.yaml'
        cfg=yaml.safe_load(path.read_text())
        registered_amp_init_scale=cfg.get('amp_init_scale',1024.)
        if name=='mrfs':
            cfg=copy.deepcopy(cfg)
            cfg['mechanism']['attention_precision']='fp32'
            cfg['fusion_variant']='AUTHOR_IGMA_PCA_IMAGELOSS_V1_ATTN_FP32'
        if name=='cfformer' and cfformer_amp_init_scale is not None:
            cfg=copy.deepcopy(cfg)
            cfg['amp_init_scale']=float(cfformer_amp_init_scale)
        validate_config(cfg)
        assert cfg['method']==method and cfg['dataset']=='WHU-OPT-SAR_PAD_RGB'
        assert cfg['classes']==7 and cfg['seed']==cfg['init_seed']==100
        assert cfg['microbatch']==cfg['effective_batch_size']==16 and cfg['accumulation_steps']==1
        assert cfg['epochs']==100 and cfg['training_group']=='full'
        comparison_cfg=copy.deepcopy(cfg)
        # Explicit method-specific loss-scale exception; actual cfg/receipt retains the override.
        if name=='cfformer' and cfformer_amp_init_scale is not None:
            comparison_cfg['amp_init_scale']=registered_amp_init_scale
        current=comparison_signature(comparison_cfg)
        if signature is None:signature=current
        if current!=signature:raise RuntimeError('Different common comparison conditions: '+method)
        items.append((method,cfg,path))
    return items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--cfformer-amp-init-scale',type=float,choices=(1024.,512.,256.,128.),default=None,help='Explicit CFFormer-only AMP loss scale; fresh tagged pilot; no override for other methods')
    parser.add_argument('--resume-run',type=Path,help='Continue an existing serial experiment, preserving completed methods')
    args=parser.parse_args()
    if args.plan:
        root=ROOT if installation().get('main_directory_installed') else STAGE
        items=load_items(root,args.cfformer_amp_init_scale)
        resume_details=None
        if args.resume_run:
            selected=args.resume_run.resolve()
            assert selected.parent==ROOT/'runs' and selected.name.startswith('whu_seed100_extra6_mrfs_attnfp32_pilot1_full100_')
            previous=json.loads((selected/'progress.json').read_text())
            resume_details={'run':str(selected),'previous_status':previous['status'],
                'completed_methods':[x['method'] for x in previous.get('completed',[])]}
        print(json.dumps({'methods':[m for m,_,_ in items],'dataset':'WHU RGB+SAR, seven classes',
            'seed':100,'actual_batch':16,'accumulation_steps':1,'pilot_epochs_per_method':1,
            'formal_epochs_per_method':100,'serial':True,'on_failure':'stop and preserve checkpoints',
            'post_training':'held-out test, fusion GFLOPs, full-model AMP timing warmup20/repeats100',
            'config_source':str(root),'installation':installation()['status'],'training_started':False,
            'resume':resume_details,'cfformer_amp_init_scale':next(c['amp_init_scale'] for m,c,_ in items if m=='cfformer_r18_fpn64'),'comparison_exception':'Explicit CFFormer AMP initial loss scale override only; actual scale retained in config and receipt' if args.cfformer_amp_init_scale is not None else None,'numerical_adaptation':{'mrfs':'self/cross attention FP32; other modules AMP','restart':'new pilot1 and full100, no previous MRFS checkpoint reused'}},indent=2))
        return
    wait_installation()
    import torch,yaml
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    lock_path=ROOT/'runs/.potsdam_seed100_serial.lock';lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a+') as lock:
        print('Waiting for the shared training GPU serial lock...',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Recheck installation while holding the same lock as other serial groups.
        if installation().get('status')!='INSTALLED':raise RuntimeError('Installation state changed')
        items=load_items(ROOT,args.cfformer_amp_init_scale)
        from rsbench_innovation import runtime
        if args.resume_run:
            run=args.resume_run.resolve()
            assert run.parent==ROOT/'runs' and run.name.startswith('whu_seed100_extra6_mrfs_attnfp32_pilot1_full100_')
            plan=json.loads((run/'plan.json').read_text())
            assert len(plan['methods'])==len(items) and set(plan['methods'])=={x[0] for x in items}, 'Resume method set differs'
            runtime.write_json(run/'execution_order_override.json',{'original_plan_order':plan['methods'],'execution_order':[x[0] for x in items],'reason':'CFFormer last; any CFFormer AMP loss-scale override is recorded separately','time_unix':time.time()})
        else:
            run=ROOT/'runs'/f'whu_seed100_extra6_mrfs_attnfp32_pilot1_full100_{datetime.now(ZoneInfo('Asia/Shanghai')):%Y%m%d_%H%M%S}_{os.getpid()}'
            run.mkdir(exist_ok=False)
            for folder in ('configs','logs','pilot','full','efficiency'):(run/folder).mkdir()
            runtime.write_json(run/'plan.json',{'methods':[x[0] for x in items],'seed':100,'actual_batch':16,'pilot_epochs':1,'formal_epochs':100})
        env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        cli=[sys.executable,'-B','-u',str(ROOT/'tools/innovation_benchmark.py')]
        print('Outputs: '+str(run),flush=True)
        if args.cfformer_amp_init_scale is not None:
            runtime.write_json(run/'cfformer_amp_scale_override.json',{
                'method':'cfformer_r18_fpn64','original_amp_init_scale':1024.,
                'new_amp_init_scale':args.cfformer_amp_init_scale,
                'reason':'Previous pilot had one AMP skipped update; rerun a fresh tagged pilot without weakening validation',
                'amp_enabled':True,'learning_rate_batch_seed_unchanged':True,
                'old_pilot_preserved':True,'time_unix':time.time()})

        if not args.resume_run:
            preserved=[]
            for historical_name,method in (
                ('whu_seed100_extra8_pilot1_full100_20261102_092212_171160','sigma_r18_fpn64'),
                ('whu_seed100_extra7_pilot1_full100_20261103_164123_1903763','taffn_r18_fpn64')):
                historical=ROOT/'runs'/historical_name
                receipt_path=historical/'full'/method/'receipt.json'
                receipt=json.loads(receipt_path.read_text())
                if receipt.get('status')!='COMPLETED' or receipt.get('epochs_completed')!=100:
                    raise ValueError('Historical result not completed: '+str(receipt_path))
                preserved.append({'method':method,'receipt':str(receipt_path),
                    'receipt_sha256':runtime.file_sha(receipt_path),
                    'source_sha256':receipt['source_sha256']})
            runtime.write_json(run/'continuation.json',{'preserved':preserved,
                'current_source_sha256':runtime.source_lock()['sha256'],
                'failed_mrfs_run':str(ROOT/'runs/whu_seed100_extra7_pilot1_full100_20261103_164123_1903763/full/mrfs_r18_fpn64'),
                'numerical_adaptation':'MRFS self/cross-attention submodules FP32, other modules AMP; fresh pilot1 + full100',
                'historical_results_unchanged':True})
        completed=[]
        def invoke(arguments,logfile):
            with logfile.open('a') as log:
                proc=subprocess.Popen(cli+arguments,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                    if proc.wait():raise RuntimeError('Experiment stopped; see '+str(logfile))
                except BaseException:
                    if proc.poll() is None:proc.terminate();proc.wait()
                    raise
        for index,(method,base,origin) in enumerate(items,1):
            directory=run/'full'/method
            profile=run/'efficiency'/f'{method}_amp256.json'
            receipt_path=directory/'receipt.json'
            if receipt_path.exists():
                receipt=json.loads(receipt_path.read_text())
                assert receipt['status']=='COMPLETED' and receipt['epochs_completed']==100
                saved=json.loads((directory/'config.json').read_text())
                expected=copy.deepcopy(base)
                strip=lambda c:{k:v for k,v in c.items() if k not in {'recipe_status','pilot_receipt','pilot_epochs'}}
                assert runtime.canonical(strip(saved))==runtime.canonical(strip(expected)),'Completed recipe differs'
                assert receipt['config_sha256']==runtime.digest(saved)
                assert receipt['source_sha256']==runtime.source_lock()['sha256'],'Completed source differs'
                assert receipt['checkpoint_sha256']==runtime.file_sha(directory/'best.pt')
                full_path=run/'configs'/f'{method}_seed100.yaml'
                assert runtime.canonical(yaml.safe_load(full_path.read_text()))==runtime.canonical(saved)
                if not profile.exists():
                    invoke(['--profile','--device','cuda','--config',str(full_path),'--checkpoint',str(directory/'best.pt'),'--receipt',str(receipt_path),'--size','256','--output',str(profile)],run/'logs'/f'{method}_profile.log')
                measured=json.loads(profile.read_text())
                assert measured['checkpoint_sha256']==receipt['checkpoint_sha256']
                completed.append({'method':method,'receipt':str(receipt_path),'test_metrics':str(directory/'test_metrics.json'),'efficiency':str(profile)})
                print('Preserved completed method: '+method,flush=True)
                continue
            runtime.write_json(run/'progress.json',{'status':'RUNNING','index':index,'method':method,'completed':completed})
            try:
                print(f'[{index}/{len(items)}] {method}: pilot1 then full100',flush=True)
                pilot=copy.deepcopy(base);pilot['pilot_epochs']=1
                tag=('_amp'+format(args.cfformer_amp_init_scale,'g')) if method=='cfformer_r18_fpn64' and args.cfformer_amp_init_scale is not None else ''
                pilot_path=run/'configs'/f'{method}{tag}_pilot.yaml'
                if pilot_path.exists():assert runtime.canonical(yaml.safe_load(pilot_path.read_text()))==runtime.canonical(pilot)
                else:pilot_path.write_text(yaml.safe_dump(pilot,sort_keys=False))
                pilot_dir=run/'pilot'/(method+tag)
                if not (pilot_dir/'receipt.json').exists():
                    arguments=['--train','--pilot','--device','cuda','--config',str(pilot_path),'--run-dir',str(pilot_dir)]
                    if pilot_dir.exists():
                        assert (pilot_dir/'last.pt').exists(),'Pilot lacks a recovery checkpoint'
                        arguments+=['--resume',str(pilot_dir/'last.pt')]
                    invoke(arguments,run/'logs'/f'{method}{tag}_pilot.log')
                full=copy.deepcopy(pilot);full['recipe_status']='LOCKED'
                full['pilot_receipt']={'path':str(pilot_dir/'receipt.json'),'sha256':runtime.file_sha(pilot_dir/'receipt.json')}
                runtime._prepare_training(full,False)
                full_path=run/'configs'/f'{method}_seed100.yaml'
                if full_path.exists():assert runtime.canonical(yaml.safe_load(full_path.read_text()))==runtime.canonical(full)
                else:full_path.write_text(yaml.safe_dump(full,sort_keys=False))
                directory=run/'full'/method
                arguments=['--train','--device','cuda','--config',str(full_path),'--run-dir',str(directory)]
                if directory.exists():
                    assert (directory/'last.pt').exists(),'Full run lacks a recovery checkpoint'
                    arguments+=['--resume',str(directory/'last.pt')]
                invoke(arguments,run/'logs'/f'{method}_train.log')
                receipt=json.loads((directory/'receipt.json').read_text())
                assert receipt['status']=='COMPLETED' and receipt['epochs_completed']==100
                profile=run/'efficiency'/f'{method}_amp256.json'
                invoke(['--profile','--device','cuda','--config',str(full_path),'--checkpoint',str(directory/'best.pt'),'--receipt',str(directory/'receipt.json'),'--size','256','--output',str(profile)],run/'logs'/f'{method}_profile.log')
                completed.append({'method':method,'receipt':str(directory/'receipt.json'),'test_metrics':str(directory/'test_metrics.json'),'efficiency':str(profile)})
            except BaseException as exc:
                runtime.write_json(run/'progress.json',{'status':'FAILED','method':method,'error':str(exc),'completed':completed});raise
        runtime.write_json(run/'progress.json',{'status':'COMPLETED','completed':completed})
        print('Completed remaining six methods: '+str(run),flush=True)

if __name__=='__main__':main()
