"""CMSS train-only phase and checked transfer into the common supervised runner."""
import copy,hashlib,json,math,time
from pathlib import Path
import torch
from . import runtime
from .mamba2_1102 import CMSSPretrainer

FORMAT='CMSS_R18_FUSION_PRETRAIN_V1'
GROUP='R18_IMAGENET_PLUS_TRAINONLY_CMSS100_EXPLICIT'
VARIANT='AUTHOR_MCMF8DIR_UDEC6_CMSS100_THEN_CE100_V1'

def train_signature(cfg):
    return runtime.digest({'train_manifest_sha256':runtime.file_sha(cfg['manifests']['train']),
        **{k:cfg.get(k) for k in ('dataset','protocol','normalization','train_crop','opt_channels','sar_channels','seed','init_seed')}})

def load_transfer(model,cfg):
    record=cfg['cmss_pretraining'];path=Path(record['path'])
    if not path.is_file() or runtime.file_sha(path)!=record['sha256']:raise ValueError('CMSS checkpoint missing or SHA256 mismatch')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('format')!=FORMAT or state.get('epoch_completed')!=99:raise ValueError('CMSS requires completed100epoch final checkpoint')
    if state['locks']['source']!=runtime.source_lock() or state['locks']['train_signature']!=train_signature(cfg) or state['locks']['data']['fingerprint_sha256']!=runtime.data_identity(cfg)['fingerprint_sha256']:raise ValueError('CMSS transfer source/train data identity mismatch')
    encoder={k.removeprefix('encoders.'):v for k,v in state['model'].items() if k.startswith('encoders.')}
    fusion={k.removeprefix('fusion.'):v for k,v in state['model'].items() if k.startswith('fusion.')}
    model.encoders.load_state_dict(encoder,strict=True);model.fusion.load_state_dict(fusion,strict=True)
    model.fusion.metadata.update(fusion_variant=VARIANT,fusion_pretrained=True,cmss_pretraining={'checkpoint':str(path),'sha256':record['sha256'],'pretrain_epochs':100,'finetune_epochs':100,'native_pretrain_epochs':300,'same_budget_main_cohort':False,'mask_ratio':.5,'patch_size':32,'mask_location':'after host stride4 stem','target':'sum of full-grid masked RGB and auxiliary MSE; normalized common inputs','source_missing_EncFusDec':'explicit compatible released-MCFMamba reconstruction variant'})

def pretrain(cfg,recipe,device,run_dir,resume=None):
    from .model import build
    runtime.validate(cfg)
    if cfg['method']!='mcfmamba_r18_fpn64' or cfg.get('cmss_pretraining') is not None or cfg['seed']!=100 or cfg['init_seed']!=100 or cfg['microbatch']!=16 or cfg['accumulation_steps']!=1:raise ValueError('CMSS phase starts from the registered fresh R18 MCF, seed100, actualB16')
    if recipe.get('format')!=FORMAT or recipe.get('pretrain_epochs')!=100 or recipe.get('mask_ratio')!=.5 or recipe.get('mask_patch_size')!=32 or recipe.get('model_patch_size')!=4:raise ValueError('Explicit registered CMSS100/comp.5/patch32/4 recipe required')
    run_dir=Path(run_dir)
    if resume is None:run_dir.mkdir(parents=True,exist_ok=False)
    elif Path(resume).resolve().parent!=run_dir.resolve():raise ValueError('Resume must use original run directory')
    if (run_dir/'receipt.json').exists():raise ValueError('Completed CMSS run cannot be overwritten')
    locks={'source':runtime.source_lock(),'data':runtime.data_identity(cfg),'train_signature':train_signature(cfg),'base_config_sha256':runtime.digest(cfg),'recipe':recipe,
        'environment':{'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}}
    runtime.seed_all(100);model=CMSSPretrainer(build(cfg)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    batches=len(runtime.make_loader(cfg,'train',0));total=100*batches
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:(1-min(step,total)/max(total,1))**.9)
    scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale']) if device.type=='cuda' and cfg['amp'] else None
    start=0;history=[]
    if resume:
        state=runtime.load_checkpoint(resume,model,opt,sched,scaler,locks,device);start=state['epoch_completed']+1;history=state['history']
    runtime.write_json(run_dir/'locks.json',locks);start_time=time.perf_counter()
    for epoch in range(start,100):
        epoch_start=time.perf_counter();model.train();loss_sum=samples=updates=skips=0
        for a,b,_labels,_ids in runtime.make_loader(cfg,'train',epoch):
            a,b=a.to(device),b.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=device.type=='cuda' and cfg['amp']):_prediction,loss,_masks=model(a,b)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CMSS objective')
            if scaler is None:loss.backward()
            else:scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
            if scaler is None:
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite CMSS gradient')
                opt.step();did_step=True
            else:
                previous=scaler.get_scale();scaler.step(opt);scaler.update();did_step=scaler.get_scale()>=previous
            if did_step:sched.step();updates+=1
            else:skips+=1
            loss_sum+=float(loss.detach())*len(a);samples+=len(a)
        history.append({'epoch':epoch+1,'reconstruction_loss':loss_sum/samples,'samples':samples,'optimizer_updates':updates,'amp_skipped_updates':skips,'elapsed_seconds':time.perf_counter()-epoch_start})
        runtime.save_checkpoint(run_dir/'last.pt',model,opt,sched,scaler,epoch,locks,history,0.,device)
        state=torch.load(run_dir/'last.pt',map_location='cpu',weights_only=False);state['format']=FORMAT
        temp=run_dir/'last.format.tmp';torch.save(state,temp);temp.replace(run_dir/'last.pt');del state
        runtime.write_json(run_dir/'history.json',history);print(json.dumps(history[-1]),flush=True)
    receipt={'format':FORMAT,'status':'COMPLETED','scope':'TRAIN_ONLY_CMSS_PRETRAIN_NOT_ACCURACY','epochs':100,'source_native_epochs':300,'checkpoint':str((run_dir/'last.pt').resolve()),'sha256':runtime.file_sha(run_dir/'last.pt'),'elapsed_seconds_this_invocation':time.perf_counter()-start_time,'checkpoint_selection':'last epoch100; no val/test consulted','train_signature':train_signature(cfg),'extra_budget_must_be_reported':True}
    costs=reconstruction_cost(cfg,device,model);runtime.write_json(run_dir/'cmss_forward_cost.json',costs)
    receipt['GFLOPs_fusion_plus_reconstruction_forward_reference']=costs['GFLOPs_fusion'];receipt['total_recorded_epoch_seconds']=sum(x['elapsed_seconds'] for x in history)
    runtime.write_json(run_dir/'receipt.json',receipt);return receipt

def prepare_finetune(cfg,checkpoint):
    cfg=copy.deepcopy(cfg);path=Path(checkpoint).resolve();state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('format')!=FORMAT or state.get('epoch_completed')!=99:raise ValueError('Completed CMSS100 checkpoint required')
    if state['locks']['source']!=runtime.source_lock() or state['locks']['train_signature']!=train_signature(cfg) or state['locks']['data']['fingerprint_sha256']!=runtime.data_identity(cfg)['fingerprint_sha256']:raise ValueError('CMSS source/train identity changed')
    cfg.update(cmss_pretraining={'path':str(path),'sha256':runtime.file_sha(path)},fusion_variant=VARIANT,pretrained_resource_group=GROUP,experiment_cohort='MCFMAMBA_CMSS100_THEN_CE100_EXTRA_BUDGET',recipe_status='PILOT_REQUIRED')
    return cfg


class CMSSCostView(torch.nn.Module):
    """Fixed-mask eval reference for reconstruction-forward cost; no segmentation head or labels."""
    def __init__(self,pretrainer):
        super().__init__();self.method='mcfmamba_r18_fpn64'
        self.encoders=pretrainer.encoders;self.fusion=pretrainer.fusion;self.expand=pretrainer.expand;self.predict=pretrainer.predict
    def forward(self,a,b):
        # Constant complementary patch32 layout; data/mask arithmetic has the same graph as random source masks.
        side=a.shape[-1];indices=torch.arange(side//32,device=a.device)
        grid=((indices[:,None]+indices[None,:])%2).repeat_interleave(8,0).repeat_interleave(8,1)[None,None]
        masks=(grid.to(a.dtype).expand(len(a),1,-1,-1),(1-grid).to(a.dtype).expand(len(a),1,-1,-1))
        features=self.fusion.forward_features(self.encoders,a,b,masks=masks)
        return self.predict(self.expand(features[0]))

def reconstruction_cost(cfg,device,pretrainer):
    from .flops import measure,require_complete
    view=CMSSCostView(pretrainer)
    modes={m:m.training for m in pretrainer.modules()}
    try:
        result=require_complete(measure(cfg,device,view))
        result.update(scope='CMSS_TRAINING_ONLY_RECONSTRUCTION_FORWARD_EVAL_REFERENCE',ranking_eligible=False,
            scope_definition={'fusion':'mask multiply, four MCMF, six VSS feature decoder, final patch expansion and4-channel reconstruction head; host excluded'},
            backward_optimizer_and_BN_training_work_included=False,segmentation_FPN_included=False,
            mask_reference='fixed complementary32x32 checkerboard; mask generation integer/memory work excluded')
        return result
    finally:
        for module,mode in modes.items():module.training=mode
