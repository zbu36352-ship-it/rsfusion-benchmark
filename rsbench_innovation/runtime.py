"""Auditable shared-backbone training, epoch-boundary recovery and measurement.

A diagnostic graph check never produces ranked accuracy/latency. Training uses
real audited paired data; no synthetic training fallback exists.
"""
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from rsbench.data import PairedDataset, audit_splits, verify_fingerprints
from .metrics import Confusion, METRIC_PROTOCOL

ROOT=Path(__file__).resolve().parents[1]


def canonical(value):
    if isinstance(value,dict): return {str(k):canonical(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [canonical(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(canonical(value),indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(temp,path)


def source_lock():
    files={}
    for directory in ('rsbench_innovation','third_party_innovation','rsbench_faithful_v2','rsbench_mechanism_v2','rsbench_mechanism','rsbench_faithful','rsbench_m','rsbench','third_party_m'):
        for path in sorted((ROOT/directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in {'.pyc','.pyo'}:
                files[path.relative_to(ROOT).as_posix()]=file_sha(path)
    faithful_cli=ROOT/'tools/faithful_v2_benchmark.py'
    if faithful_cli.exists(): files[faithful_cli.relative_to(ROOT).as_posix()]=file_sha(faithful_cli)
    v2_cli=ROOT/'tools/innovation_benchmark.py'
    if v2_cli.exists(): files[v2_cli.relative_to(ROOT).as_posix()]=file_sha(v2_cli)
    cli=ROOT/'tools/mechanism_benchmark.py' 
    if cli.exists(): files[cli.relative_to(ROOT).as_posix()]=file_sha(cli)
    import inspect
    import torchvision
    import torchvision.models.resnet as resnet_module
    import torchvision.models.swin_transformer as swin_module
    from rsbench_mechanism.backbone import ATTENTION_SOURCE_SHA256
    external={}
    for name,module in [('torchvision_resnet',resnet_module),('torchvision_swin',swin_module)]:
        filename=Path(inspect.getsourcefile(module))
        external[name]={'path':str(filename),'sha256':file_sha(filename)}
    optional_manifest=ROOT/'.mechanism_deps/dependency_manifest.json'
    if optional_manifest.is_file():
        external['isolated_scan_manifest']={'path':str(optional_manifest),'sha256':file_sha(optional_manifest)}
    from mmcv.cnn import ConvModule
    from mmengine.model import BaseModule
    import mmcv,mmengine
    external['mmcv_version']=mmcv.__version__
    external['mmengine_version']=mmengine.__version__
    for dependency,cls in [('mmcv_ConvModule',ConvModule),('mmengine_BaseModule',BaseModule),('torch_SyncBatchNorm',torch.nn.SyncBatchNorm)]:
        dependency_file=Path(inspect.getsourcefile(cls))
        external[dependency]={'path':str(dependency_file),'sha256':file_sha(dependency_file)}
    external['torchvision_version']=torchvision.__version__
    external['attention_AST_input_sha256']=ATTENTION_SOURCE_SHA256
    try:
        import pywt
        external['pywavelets']={'version':pywt.__version__,'implementation_sha256':file_sha(inspect.getsourcefile(pywt.dwt2))}
    except ImportError:external['pywavelets']=None
    identity={'files':files,'external_host_source':external}
    return {**identity,'sha256':digest(identity)}


def validate(cfg):
    from .model import validate_config
    validate_config(cfg)
    if cfg.get('task','segmentation')=='patch_classification' and cfg.get('label_scope')!='patch_center':
        raise ValueError('Patch task requires explicit label_scope=patch_center')
    if cfg.get('task','segmentation')=='segmentation' and cfg.get('label_scope','all_valid_pixels')!='all_valid_pixels':
        raise ValueError('Dense task requires all_valid_pixels label scope')


def executed_comparison_signature(cfg,data):
    from .protocol import comparison_signature
    executed=copy.deepcopy(cfg)
    executed['split_sha256']=data['splits']['manifest_sha256']
    executed['data_fingerprint_sha256']=data['fingerprint_sha256']
    return comparison_signature(executed)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available(): raise ValueError('CUDA recovery requires CUDA; no cross-device reproducibility claim')
        torch.cuda.set_rng_state_all(state['cuda'])


class EpochDataset(Dataset):
    """Per-index/epoch augmentation independent of model RNG and worker order."""
    def __init__(self,dataset,seed,task='segmentation',epoch=0):
        self.dataset=dataset;self.seed=seed;self.task=task;self.epoch=epoch
    def __len__(self): return len(self.dataset)
    def __getitem__(self,index):
        payload=f'{self.seed}:{self.epoch}:{index}'.encode()
        sample_seed=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')%(2**32)
        py_state=random.getstate();np_state=np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sample_seed);random.seed(sample_seed);np.random.seed(sample_seed)
                a,b,target,identifier=self.dataset[index]
        finally:
            random.setstate(py_state);np.random.set_state(np_state)
        if self.task=='patch_classification':
            crop=getattr(self.dataset,'cfg',{}).get('train_crop')
            if crop is not None:
                h,w=target.shape[-2:]
                if min(h,w)<crop:raise ValueError('Registered patch crop exceeds validation/test image')
                top,left=(h-crop)//2,(w-crop)//2
                a=a[...,top:top+crop,left:left+crop];b=b[...,top:top+crop,left:left+crop]
                target=target[top:top+crop,left:left+crop]
            target=target[target.shape[-2]//2,target.shape[-1]//2]
        return a,b,target,identifier


def data_identity(cfg,verify=True):
    if not {'train','val','test'}.issubset(cfg.get('manifests',{})):
        raise ValueError('Require real train/val/test manifests')
    if not cfg.get('data_fingerprint_manifest') or not cfg.get('data_fingerprint_sha256'):
        raise ValueError('Real data must have configured content fingerprints')
    status=verify_fingerprints(cfg) if verify else 'NOT_RECHECKED'
    if verify and status!='VERIFIED': raise ValueError('Data fingerprints not verified')
    splits=audit_splits(cfg['manifests'],strict_scene=bool(cfg.get('strict_scene',True)))
    return {'fingerprint_sha256':cfg['data_fingerprint_sha256'],'splits':splits,
            'preprocessing_sha256':digest({k:cfg.get(k) for k in ('normalization','label_map','train_crop','opt_channels','sar_channels','classes','task','label_scope','train_tail_policy','class_weight_policy','class_weights','eval_mode','eval_tile_size','experiment_cohort')})}


def make_loader(cfg,split,epoch=0):
    train=split=='train'
    dataset=EpochDataset(PairedDataset(cfg['manifests'][split],cfg,train=train),int(cfg['seed']),cfg.get('task','segmentation'),epoch)
    generator=torch.Generator().manual_seed(int(cfg['seed'])+7919*epoch+(0 if train else 1000000))
    return DataLoader(dataset,batch_size=int(cfg.get('microbatch',2)) if train else int(cfg.get('eval_batch_size',1)),
        shuffle=train,num_workers=int(cfg.get('workers',0)),drop_last=train,generator=generator,
        persistent_workers=False,pin_memory=torch.cuda.is_available())


def _validate_prediction(cfg,logits,target):
    task=cfg.get('task','segmentation')
    rank=4 if task=='segmentation' else 2
    if logits.ndim!=rank or logits.shape[0]!=target.shape[0] or logits.shape[1]!=cfg['classes']:
        raise ValueError('Task, class count or batch shape mismatch')
    if logits.argmax(1).shape!=target.shape: raise ValueError('Label scope/spatial shape mismatch')
    if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')


def train_epoch(cfg,model,loader,optimizer,scheduler=None,scaler=None):
    """Common CE by valid pixels; innovation regularizers by actual samples.

    MoBa hard-pixel CE is intentionally a source-style microbatch mean; this
    is not a claim of global hard-pixel mining across accumulation windows.
    """
    model.train();device=next(model.parameters()).device
    iterator=iter(loader);accumulation=int(cfg.get('accumulation_steps',8))
    steps=skipped=samples=0;totals={};counts={}
    while True:
        window=list(itertools.islice(iterator,accumulation))
        if not window:break
        denominator={}
        for _,_,t,_ in window:
            for name,value in model.objective_denominators(t).items():denominator[name]=denominator.get(name,0)+value
        optimizer.zero_grad(set_to_none=True)
        for a,b,target,_ in window:
            a,b,target=a.to(device),b.to(device),target.to(device)
            with torch.autocast(device.type,enabled=bool(cfg.get('amp',False)) and device.type=='cuda'):
                logits=model(a,b);_validate_prediction(cfg,logits,target)
                parts=model.loss_components(logits,target)
                loss=sum(value/(denominator[name] if denominator[name]>0 else 1)*weight for name,(value,_,weight) in parts.items())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite registered fusion-innovation objective')
            if scaler is None:loss.backward()
            else:scaler.scale(loss).backward()
            for name,(value,count,weight) in parts.items():
                totals[name]=totals.get(name,0)+float(value.detach())*weight;counts[name]=counts.get(name,0)+count
            samples+=len(target)
        if scaler is not None:scaler.unscale_(optimizer)
        if cfg.get('grad_clip',1.) is not None:torch.nn.utils.clip_grad_norm_(model.parameters(),float(cfg.get('grad_clip',1.)))
        finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
        if scaler is None:
            if not finite:raise FloatingPointError('Nonfinite fusion-innovation gradients')
            optimizer.step();did_step=True
        else:
            previous=scaler.get_scale();scaler.step(optimizer);scaler.update();did_step=scaler.get_scale()>=previous
        if did_step:
            steps+=1
            if scheduler is not None:scheduler.step()
        else:skipped+=1
    if not samples:raise ValueError('No training samples')
    means={name:totals[name]/(counts[name] if counts[name]>0 else 1) for name in totals}
    return {'CE':means.get('main',0.),'extra_objective':sum(v for k,v in means.items() if k!='main'),
            'objective_components':means,'samples':samples,'valid_labels':counts.get('main',0),
            'optimizer_steps':steps,'amp_skipped_updates':skipped,
            'accumulation_policy':'each objective normalized by its own valid-label/weight denominator; amplitude by samples; actual partial window'}




def predict_evaluation(cfg,model,a,b):
    """Explicit nonoverlapping native-size stitching; no resize or lost pixels."""
    if cfg.get('eval_mode','whole')=='whole':return model(a,b)
    if cfg['eval_mode']!='tiled_nonoverlap':raise ValueError('Unknown evaluation mode')
    tile=int(cfg['eval_tile_size']);h,w=a.shape[-2:]
    if h%tile or w%tile or b.shape[-2:]!=(h,w):
        raise ValueError('Nonoverlap evaluation requires aligned exact multiples of tile size')
    rows=[]
    for top in range(0,h,tile):
        cols=[]
        for left in range(0,w,tile):
            x=a[...,top:top+tile,left:left+tile];y=b[...,top:top+tile,left:left+tile]
            z=model(x,y)
            if z.shape!=(len(a),cfg['classes'],tile,tile):raise ValueError('Tile output shape mismatch')
            cols.append(z)
        rows.append(torch.cat(cols,dim=-1))
    return torch.cat(rows,dim=-2)


def evaluate(cfg,model,loader):
    device=next(model.parameters()).device;model.eval();metrics=Confusion(cfg['classes'],255);samples=0
    with torch.inference_mode():
        for a,b,target,_ in loader:
            a,b,target=a.to(device),b.to(device),target.to(device)
            with torch.autocast(device.type,enabled=bool(cfg.get('amp',False)) and device.type=='cuda'):
                logits=predict_evaluation(cfg,model,a,b)
            _validate_prediction(cfg,logits,target);metrics.update(logits,target);samples+=len(target)
    return {'samples':samples,'task':cfg.get('task','segmentation'),'label_scope':cfg.get('label_scope','all_valid_pixels'),**metrics.compute()}


def save_checkpoint(path,model,optimizer,scheduler,scaler,epoch,locks,history,best_score,device):
    state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
           'scaler':scaler.state_dict() if scaler is not None else None,'epoch_completed':epoch,
           'locks':locks,'rng':rng_state(),'history':history,'best_score':best_score,'device':str(device),
           'recovery_scope':'epoch_boundary; no mid-epoch continuation'}
    path=Path(path);temp=path.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,path)


def load_checkpoint(path,model,optimizer,scheduler,scaler,locks,device):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['locks']!=locks: raise ValueError('Recovery rejected: config/source/data identity changed')
    if state['device']!=str(device): raise ValueError('Recovery device differs from saved device')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    if (state['scaler'] is None)!=(scaler is None): raise ValueError('Recovery AMP scaler mismatch')
    if scaler is not None: scaler.load_state_dict(state['scaler'])
    restore_rng(state['rng'])
    return state


def validate_pilot_receipt(cfg):
    """Only completed, same-graph, same-data pilot can unlock a full run."""
    record=cfg.get('pilot_receipt',{})
    path=Path(record.get('path',''))
    if not path.is_file() or file_sha(path)!=record.get('sha256'):
        raise ValueError('Full training requires a real SHA-pinned pilot receipt')
    receipt=json.loads(path.read_text())
    pilot_config_path=path.parent/'config.json'
    if not pilot_config_path.is_file():raise ValueError('Pilot config snapshot missing')
    pilot_config=json.loads(pilot_config_path.read_text())
    if digest(pilot_config)!=receipt.get('config_sha256'):
        raise ValueError('Pilot config snapshot hash mismatch')
    excluded={'recipe_status','pilot_receipt','pilot_epochs'}
    strip=lambda x:{k:v for k,v in x.items() if k not in excluded}
    if canonical(strip(cfg))!=canonical(strip(pilot_config)):raise ValueError('Full recipe differs from pilot recipe')
    if receipt.get('status')!='COMPLETED' or receipt.get('scope')!='PILOT_NOT_BENCHMARK':
        raise ValueError('Pilot did not complete')
    if receipt.get('source_sha256')!=source_lock()['sha256']:
        raise ValueError('Pilot source differs from current innovation graph')
    if receipt.get('identity',{}).get('method')!=cfg['method'] or receipt.get('seeds')!=[cfg['seed']]:
        raise ValueError('Pilot method/seed mismatch')
    if receipt.get('data')!=data_identity(cfg):raise ValueError('Pilot data identity mismatch')
    history=receipt.get('history',[])
    if not history or len(history)!=receipt.get('epochs_completed') or len(history)>2:
        raise ValueError('Missing pilot training evidence')
    for row in history:
        stats=row.get('train',{})
        if stats.get('optimizer_steps',0)<1 or stats.get('amp_skipped_updates',0)!=0:
            raise ValueError('Pilot lacks successful unskipped updates')
        if not math.isfinite(float(stats.get('CE',float('nan')))) or not math.isfinite(float(row.get('val',{}).get('mIoU',float('nan')))):
            raise ValueError('Nonfinite pilot objective/validation')
    return receipt


def _prepare_training(cfg,pilot,skip_pilot=False):
    if cfg.get('method')=='mft_sliding_r18':
        raise ValueError('Exact sliding MFT is inference only; train mft_patch_r18 then load its state_dict strictly into sliding model')
    validate(cfg)
    if cfg.get('purpose')!='benchmark': raise ValueError('Training requires purpose=benchmark and pinned host pretraining')
    if skip_pilot:
        from .swin_host import WHU_COHORT
        if pilot:raise ValueError('skip_pilot and pilot are mutually exclusive')
        whu_swin = (cfg.get('dataset'), cfg.get('experiment_cohort'), cfg.get('backbone')) == (
            'WHU-OPT-SAR_PAD_RGB', WHU_COHORT, 'swin_t')
        potsdam = (cfg.get('dataset'), cfg.get('experiment_cohort')) == (
            'POTSDAM_AAMANTE_RGB_NDSM', 'POTSDAM_AAMANTE_INNOVATION_BATCH16_V1')
        if not (whu_swin or potsdam):
            raise ValueError('Pilot waiver requires a registered explicit cohort')
        waiver=cfg.get('pilot_waiver',{})
        if cfg.get('recipe_status')!='USER_WAIVED_PILOT' or waiver.get('authorization')!='explicit_user_request' or not waiver.get('reason'):
            raise ValueError('Explicit user pilot-waiver record required')
        if potsdam:
            if cfg.get('seed')!=100 or cfg.get('init_seed')!=100 or cfg.get('microbatch')!=16 or cfg.get('accumulation_steps')!=1:
                raise ValueError('Potsdam waiver requires seed100, actual batch16 and accumulation1')
            if cfg.get('classes')!=6 or cfg.get('protocol')!='POTSDAM_AAMANTE_SCENE_HOLDOUT_V1':
                raise ValueError('Potsdam six-class scene protocol required')
    else:
        if not pilot and cfg.get('recipe_status')!='LOCKED': raise ValueError('Training recipe not LOCKED; use explicit <=2epoch pilot first')
        if not pilot:validate_pilot_receipt(cfg)
    epochs=int(cfg.get('epochs',100))
    if pilot: epochs=min(int(cfg.get('pilot_epochs',1)),2)
    elif epochs!=100: raise ValueError('Registered benchmark budget is100epochs')
    if epochs<1: raise ValueError('Epoch count must be positive')
    effective=int(cfg.get('microbatch',2))*int(cfg.get('accumulation_steps',8))
    if effective!=int(cfg.get('effective_batch_size',16)): raise ValueError('microbatch*accumulation_steps must equal effective_batch_size')
    if effective!=16: raise ValueError('Registered benchmark effective batch is16')
    return epochs


def train(cfg,device,run_dir,pilot=False,resume=None,skip_pilot=False):
    from .model import build
    epochs=_prepare_training(cfg,pilot,skip_pilot)
    run_dir=Path(run_dir)
    if resume:
        resume=Path(resume).resolve()
        if resume.parent!=run_dir.resolve(): raise ValueError('Resume must use checkpoint original run directory')
        if (run_dir/'receipt.json').exists() and json.loads((run_dir/'receipt.json').read_text()).get('status')=='COMPLETED':
            raise ValueError('Completed run cannot be retrained or test-reselected')
    else: run_dir.mkdir(parents=True,exist_ok=False)
    identity=data_identity(cfg)
    locks={'config_sha256':digest(cfg),'source':source_lock(),'data':identity,'pilot':bool(pilot),
           'pilot_waiver':cfg.get('pilot_waiver') if skip_pilot else None,
           'environment':{'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
                          'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
                          'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                          'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'}}
    if resume:
        if json.loads((run_dir/'locks.json').read_text())!=canonical(locks):
            raise ValueError('Recovery rejected before mutation: saved config/source/data/environment changed')
    else:
        write_json(run_dir/'config.json',cfg);write_json(run_dir/'locks.json',locks)
    seed_all(int(cfg['seed']));model=build(cfg).to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=float(cfg['lr']),weight_decay=float(cfg.get('weight_decay',.01)))
    train_loader=make_loader(cfg,'train',0)
    updates_per_epoch=math.ceil(len(train_loader)/int(cfg.get('accumulation_steps',8)))
    total_updates=epochs*updates_per_epoch
    power=float(cfg.get('poly_power',.9))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:(1-min(step,total_updates)/max(total_updates,1))**power)
    scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=float(cfg.get('amp_init_scale',1024.))) if cfg.get('amp',False) and device.type=='cuda' else None
    start=0;history=[];best_score=-math.inf
    if resume:
        restored=load_checkpoint(resume,model,optimizer,scheduler,scaler,locks,device)
        start=restored['epoch_completed']+1;history=restored['history'];best_score=restored['best_score']
    best_path=run_dir/'best.pt'
    try:
        for epoch in range(start,epochs):
            stats=train_epoch(cfg,model,make_loader(cfg,'train',epoch),optimizer,scheduler,scaler)
            validation=evaluate(cfg,model,make_loader(cfg,'val',epoch))
            history.append({'epoch':epoch+1,'train':stats,'val':validation,'lr':scheduler.get_last_lr()})
            if validation['mIoU']>best_score:
                best_score=validation['mIoU']
                temp=best_path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'locks':locks,'epoch':epoch+1,'identity':model.identity},temp);os.replace(temp,best_path)
            save_checkpoint(run_dir/'last.pt',model,optimizer,scheduler,scaler,epoch,locks,history,best_score,device)
            write_json(run_dir/'history.json',history)
            print(json.dumps({'epoch':epoch+1,'epochs':epochs,'validation':{k:validation[k] for k in ('mIoU','mF1','Kappa','OA')},'optimizer_steps':stats['optimizer_steps']}),flush=True)
        state=torch.load(best_path,map_location='cpu',weights_only=False)
        if state['locks']!=locks: raise ValueError('Best checkpoint locks do not match')
        model.load_state_dict(state['model'],strict=True)
        # Pilot does not consult held-out test data or qualify for rankings.
        test=None if pilot else evaluate(cfg,model,make_loader(cfg,'test',0))
        from .flops import measure, require_complete
        gflops=measure(cfg,device,model)
        gflops.update(checkpoint_sha256=file_sha(best_path),weights='best validation checkpoint',
            ranking_eligible=not pilot,scope='PILOT_COMPUTE_NOT_ACCURACY' if pilot else 'TRAINED_STANDARD_INPUT_COMPUTE')
        write_json(run_dir/'gflops.json',gflops)
        require_complete(gflops)
        if test is not None:write_json(run_dir/'test_metrics.json',test)
        compact={k:v for k,v in gflops.items() if k!='operator_ledger'}
        receipt={'status':'COMPLETED','scope':'PILOT_NOT_BENCHMARK' if pilot else 'TRAINED_SHARED_BACKBONE_BENCHMARK',
                 'config_sha256':digest(cfg),'source_sha256':locks['source']['sha256'],'data':identity,
                 'comparison_signature':executed_comparison_signature(cfg,identity),
                 'checkpoint_sha256':file_sha(best_path),'checkpoint':str(best_path.resolve()),'best_epoch':state['epoch'],
                 'pilot_waived':bool(skip_pilot),'pilot_waiver':cfg.get('pilot_waiver') if skip_pilot else None,
                 'epochs_completed':epochs,'validation_mIoU':best_score,'test':test,'identity':model.identity,
                 'metric_protocol':METRIC_PROTOCOL,'gflops':compact,
                 'optimizer':'AdamW','schedule':'poly per successful optimizer update','total_planned_updates':total_updates,
                 'recovery_determinism':'RNG, data order, augmentation, optimizer/scaler/scheduler saved at epoch boundary; hardware-kernel nondeterminism may persist',
                 'runtime_device':str(device),'seeds':[cfg['seed']],'history':history}
        write_json(run_dir/'receipt.json',receipt)
        if test is not None:
            import csv
            summary={'method':cfg['method'],'seed':cfg['seed'],**{k:test[k] for k in ('mIoU','mF1','Kappa','OA')},
                'Kappa_status':test['Kappa_status'],'GFLOPs_fusion':gflops['GFLOPs_fusion'],
                'metric_protocol':METRIC_PROTOCOL,'gflops_protocol':gflops['protocol'],'gflops_formula_revision':gflops['formula_revision'],
                'checkpoint_sha256':receipt['checkpoint_sha256']}
            write_json(run_dir/'benchmark_summary.json',summary)
            with (run_dir/'benchmark_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(summary));writer.writeheader();writer.writerow(summary)

        return receipt
    except Exception as exc:
        write_json(run_dir/'failure.json',{'status':'FAILED','type':type(exc).__name__,'message':str(exc),'resume':'epoch-boundary last.pt only'})
        raise


def check_amp_step(cfg, device):
    """Exercise one real effective batch with the benchmark optimizer and AMP."""
    from .model import build
    validate(cfg)
    if device.type != 'cuda' or not cfg.get('amp'):
        raise ValueError('AMP update check requires CUDA and amp=true')
    data = data_identity(cfg)
    seed_all(cfg['seed'])
    batches = list(itertools.islice(make_loader(cfg, 'train'), cfg['accumulation_steps']))
    if sum(len(batch[2]) for batch in batches) != cfg['effective_batch_size']:
        raise ValueError('AMP update check requires one complete effective batch')
    with torch.cuda.device(device):
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        model = build(cfg).to(device)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(cfg['lr']), weight_decay=float(cfg.get('weight_decay', .01)))
        scaler = torch.amp.GradScaler('cuda', init_scale=float(cfg.get('amp_init_scale', 1024.)))
        tracked = model.head.predict.weight
        before = tracked.detach().clone()
        stats = train_epoch(cfg, model, batches, optimizer, scaler=scaler)
        if (stats['optimizer_steps'] != 1 or stats['amp_skipped_updates'] or
                not stats['valid_labels'] or torch.equal(before, tracked.detach()) or
                not all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())):
            raise FloatingPointError('Expected one finite AMP update that changes the FPN classifier')
        return {
            'status': 'PASS', 'scope': 'REAL_BATCH_AMP_OPTIMIZER_STEP', 'ranking_eligible': False,
            'config_sha256': digest(cfg), 'source_sha256': source_lock()['sha256'], 'data': data,
            'identity': model.identity, 'sample_ids': [sample for batch in batches for sample in batch[3]],
            'microbatch_shapes': [list(t.shape) for t in batches[0][:3]],
            'stats': stats, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu_free_bytes_at_start': free_bytes, 'gpu_total_bytes': total_bytes,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        }


def check(cfg,device,real_batch=False,backward=False):
    from .model import build
    validate(cfg);seed_all(int(cfg.get('seed',2026)))
    data=None
    if real_batch:
        data=data_identity(cfg)
        a,b,target,ids=next(iter(make_loader(cfg,'train',0)))
    else:
        n=int(cfg.get('microbatch',2));side=int(cfg.get('train_crop',256))
        a=torch.randn(n,3,side,side);b=torch.randn(n,1,side,side)
        target=torch.zeros((n,side,side) if cfg.get('task','segmentation')=='segmentation' else (n,),dtype=torch.long)
        ids=['SYNTHETIC_DIAGNOSTIC']*n
    model=build(cfg).to(device);model.train(backward)
    a,b,target=a.to(device),b.to(device),target.to(device)
    logits=model(a,b);_validate_prediction(cfg,logits,target)
    loss=model.loss_from_logits(logits,target)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite diagnostic loss')
    gradients=[]
    if backward:
        loss.backward()
        gradients=[name for name,p in model.named_parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('Missing/nonfinite diagnostic gradients')
    return {'status':'PASS','scope':'REAL_BATCH_STRUCTURAL_CHECK' if real_batch else 'SYNTHETIC_STRUCTURAL_CHECK',
            'ranking_eligible':False,'config_sha256':digest(cfg),'source_sha256':source_lock()['sha256'],
            'output_shape':list(logits.shape),'loss':float(loss.detach()),'gradient_tensor_count':len(gradients),
            'params':sum(p.numel() for p in model.parameters()),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'data':data,'identity':model.identity,'sample_ids':list(ids),
            'parameter_breakdown':model.parameter_breakdown(),
            'comparison_signature':executed_comparison_signature(cfg,data) if data is not None else None}


def profile(cfg,device,checkpoint,receipt_path,size=256):
    from .model import build
    validate(cfg)
    if size!=int(cfg.get('mechanism',{}).get('image_size',256)):
        raise ValueError('Profile size differs from registered fixed fusion spatial contract; no implicit resolution adaptation')
    if device.type!='cuda' or not torch.cuda.is_available(): raise ValueError('Ranked efficiency measurement requires real CUDA GPU')
    receipt=json.loads(Path(receipt_path).read_text())
    if receipt.get('status')!='COMPLETED' or receipt.get('scope')!='TRAINED_SHARED_BACKBONE_BENCHMARK':
        raise ValueError('Profile requires completed nonpilot training receipt')
    if receipt['config_sha256']!=digest(cfg) or receipt['source_sha256']!=source_lock()['sha256']:
        raise ValueError('Profile config/source identity mismatch')
    if receipt['checkpoint_sha256']!=file_sha(checkpoint): raise ValueError('Trained checkpoint SHA mismatch')
    if receipt.get('data')!=data_identity(cfg): raise ValueError('Profile data/preprocessing identity mismatch')
    if cfg.get('task','segmentation')!='segmentation' and size!=cfg.get('train_crop',256):
        raise ValueError('Patch-task resolution must match registered patch size')
    if size not in {256,512} and cfg.get('task','segmentation')=='segmentation': raise ValueError('Registered dense efficiency sizes are256/512')
    model=build(cfg).to(device).eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['locks']['config_sha256']!=digest(cfg): raise ValueError('Checkpoint config lock mismatch')
    model.load_state_dict(state['model'],strict=True)
    a=torch.randn(1,3,size,size,device=device);b=torch.randn(1,1,size,size,device=device)
    amp=bool(cfg.get('amp',False))
    with torch.inference_mode(),torch.autocast('cuda',enabled=amp):
        for _ in range(20): model(a,b)
        torch.cuda.synchronize(device);baseline=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        samples=[]
        for _ in range(100):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();model(a,b);end.record();end.synchronize();samples.append(start.elapsed_time(end))
    result={'scope':'TRAINED_FULL_MODEL_FORWARD_GPU_RESIDENT_INPUTS','method':cfg['method'],'backbone':cfg['backbone'],
            'task':cfg.get('task','segmentation'),'input_size':size,'batch':1,'warmup':20,'repeats':100,
            'precision':'AMP' if amp else 'FP32','p50_ms':float(np.percentile(samples,50)),'p95_ms':float(np.percentile(samples,95)),
            'throughput_samples_per_second':1000./float(np.mean(samples)),
            'params':sum(p.numel() for p in model.parameters()),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'parameter_breakdown':model.parameter_breakdown(),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'incremental_peak_bytes':torch.cuda.max_memory_allocated(device)-baseline,
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'gpu':torch.cuda.get_device_name(device),
            'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
            'checkpoint_sha256':receipt['checkpoint_sha256'],'config_sha256':digest(cfg),'source_sha256':receipt['source_sha256'],
            'comparison_signature':receipt.get('comparison_signature'),
            'all_timing_samples_ms':samples}
    from .flops import measure,require_complete
    gflops=require_complete(measure(cfg,device,model))
    gflops.update(checkpoint_sha256=receipt['checkpoint_sha256'],weights='verified trained checkpoint',ranking_eligible=True,scope='TRAINED_STANDARD_INPUT_COMPUTE')
    result.update(gflops=gflops,GFLOPs_fusion=gflops['GFLOPs_fusion'])
    return result
