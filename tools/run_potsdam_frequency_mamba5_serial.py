"""Potsdam five-method serial full100, explicit user-authorized pilot waiver. --plan never trains."""
import argparse,copy,fcntl,json,os,subprocess,sys,time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGE=Path('/root/projects/rsfusion-mamba2-20261102')
NAMES=('fdmfnet','msffnet','affnet','fmtunet','mcfmamba')
PREFIX='potsdam_seed100_frequency_mamba5_no_pilot_'
STATUS_PATHS=[ROOT/'reports/frequency_1102_integration/status.json',ROOT/'reports/mamba2_1102_integration/status.json']

def installations():
    return [json.loads(p.read_text()) if p.exists() else {'status':'MISSING','path':str(p)} for p in STATUS_PATHS]

def ready(states):
    return all(s.get('status')=='INSTALLED' and s.get('main_directory_installed') and s.get('gpu_amp_verified') for s in states)

def wait_installation():
    previous=None
    while True:
        states=installations()
        if ready(states):return
        for state in states:
            status=state.get('status','UNKNOWN')
            if status!='INSTALLED' and not(status.startswith('WAITING_') or status=='GPU_CHECK_RUNNING'):
                raise RuntimeError('Installation requires attention: '+str(state))
        snapshot=tuple(s['status'] for s in states)
        if snapshot!=previous:
            print('Waiting for verified installation: '+str(snapshot),flush=True);previous=snapshot
        time.sleep(30)

def items(root):
    import yaml
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from rsbench_innovation import runtime
    from rsbench_innovation.protocol import comparison_signature
    result=[];signature=None
    for name in NAMES:
        method=name+'_r18_fpn64';path=root/f'configs/innovation/resnet18/potsdam/full/{method}_seed100.yaml'
        cfg=yaml.safe_load(path.read_text());cfg=copy.deepcopy(cfg)
        assert cfg['method']==method and cfg['dataset']=='POTSDAM_AAMANTE_RGB_NDSM'
        assert cfg['seed']==cfg['init_seed']==100 and cfg['microbatch']==cfg['effective_batch_size']==16
        assert cfg['accumulation_steps']==1 and cfg['epochs']==100 and cfg['classes']==6 and cfg['training_group']=='full'
        assert cfg['amp_init_scale']==1024 and 'cmss_pretraining' not in cfg
        cfg.pop('pilot_receipt',None);cfg.pop('pilot_epochs',None)
        cfg['recipe_status']='USER_WAIVED_PILOT'
        cfg['pilot_waiver']={'authorization':'explicit_user_request','reason':'User requested these five Potsdam experiments serially with pilot skipped.','scope':'Potsdam seed100, actual batch16, accumulation1, full100; no CMSS pretraining'}
        assert runtime._prepare_training(cfg,False,skip_pilot=True)==100
        current=comparison_signature(cfg)
        if signature is None:signature=current
        assert current==signature,'Common comparison conditions differ: '+method
        result.append((method,cfg,path))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',action='store_true');parser.add_argument('--resume-run',type=Path)
    args=parser.parse_args()
    if args.plan:
        state=installations();root=ROOT if ready(state) else STAGE
        selected=items(root)
        print(json.dumps({'methods':[m for m,_,_ in selected],'dataset':'Potsdam RGB+nDSM,6classes','seed':100,'actual_batch':16,'accumulation_steps':1,'pilot_epochs':0,'formal_epochs_per_method':100,'CMSS_pretraining':False,'on_failure':'stop; preserve last.pt; use --resume-run','configuration_source':str(root),'installation':[s['status'] for s in state],'training_started':False},indent=2));return
    wait_installation()
    import torch,yaml
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    runs=ROOT/'runs';runs.mkdir(exist_ok=True)
    with (runs/'.potsdam_seed100_serial.lock').open('a+') as lock:
        print('Waiting for shared serial experiment lock...',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        if not ready(installations()):raise RuntimeError('Installation state changed')
        selected=items(ROOT)
        from rsbench_innovation import runtime
        plan={'methods':[m for m,_,_ in selected],'dataset':'Potsdam','seed':100,'actual_batch':16,'pilot_epochs':0,'formal_epochs':100,'CMSS_pretraining':False}
        if args.resume_run:
            run=args.resume_run.resolve()
            if run.parent!=runs.resolve() or not run.name.startswith(PREFIX):raise ValueError('Resume requires this script original run directory')
            assert json.loads((run/'plan.json').read_text())==plan
        else:
            run=runs/(PREFIX+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
            run.mkdir(exist_ok=False)
            for name in ('configs','logs','full','efficiency'):(run/name).mkdir()
            runtime.write_json(run/'plan.json',plan)
        print('Outputs: '+str(run),flush=True)
        env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        cli=[sys.executable,'-B','-u',str(ROOT/'tools/innovation_benchmark.py')]
        def invoke(arguments,logfile):
            with logfile.open('a') as log:
                proc=subprocess.Popen(cli+arguments,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                    if proc.wait()!=0:raise RuntimeError('Stopped; see '+str(logfile))
                except BaseException:
                    if proc.poll() is None:proc.terminate();proc.wait()
                    raise
        completed=[]
        for index,(method,cfg,origin) in enumerate(selected,1):
            try:
                print(f'[{index}/5] {method}: full100, pilot waived',flush=True)
                runtime.write_json(run/'progress.json',{'status':'RUNNING','method':method,'index':index,'completed':completed})
                config_path=run/'configs'/f'{method}_seed100.yaml'
                if config_path.exists():assert runtime.canonical(yaml.safe_load(config_path.read_text()))==runtime.canonical(cfg)
                else:config_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
                directory=run/'full'/method;receipt_path=directory/'receipt.json';profile=run/'efficiency'/f'{method}_amp256.json'
                if not receipt_path.exists():
                    command=['--train','--skip-pilot','--device','cuda','--config',str(config_path),'--run-dir',str(directory)]
                    if directory.exists():
                        if not (directory/'last.pt').exists():raise RuntimeError('No epoch-boundary last.pt for recovery: '+str(directory))
                        command+=['--resume',str(directory/'last.pt')]
                    invoke(command,run/'logs'/f'{method}_train.log')
                receipt=json.loads(receipt_path.read_text())
                assert receipt['status']=='COMPLETED' and receipt['epochs_completed']==100 and receipt['pilot_waived']
                assert receipt['config_sha256']==runtime.digest(cfg) and receipt['source_sha256']==runtime.source_lock()['sha256']
                assert receipt['checkpoint_sha256']==runtime.file_sha(directory/'best.pt')
                if not profile.exists():invoke(['--profile','--device','cuda','--config',str(config_path),'--checkpoint',str(directory/'best.pt'),'--receipt',str(receipt_path),'--size','256','--output',str(profile)],run/'logs'/f'{method}_profile.log')
                measured=json.loads(profile.read_text());assert measured['checkpoint_sha256']==receipt['checkpoint_sha256']
                completed.append({'method':method,'receipt':str(receipt_path),'test_metrics':str(directory/'test_metrics.json'),'efficiency':str(profile)})
            except BaseException as exc:
                runtime.write_json(run/'progress.json',{'status':'FAILED','method':method,'error':str(exc),'completed':completed});raise
        runtime.write_json(run/'progress.json',{'status':'COMPLETED','completed':completed});print('Completed all five: '+str(run),flush=True)

if __name__=='__main__':main()
