"""One genuine train-only AMP optimizer step per configuration, never test inference."""
import gc
import argparse
import hashlib
import json
import sys
from pathlib import Path
import yaml
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run import seed_all,make_loader
from rsbench.data import PairedDataset,audit_splits,verify_fingerprints
from rsbench.model import BenchmarkModel
from tools.nine_benchmark import METHODS,CONTROLS,source_lock,validate_config


def state_digest(part):
    h=hashlib.sha256()
    for name,value in part.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/pie_concat_100_resume.yaml');args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for AMP readiness')
    base=yaml.safe_load((ROOT/args.config).read_text())
    validate_config(dict(base,method='concat',seed=2026,init_seed=2026))
    audit=audit_splits(base['manifests'],True);fingerprints=verify_fingerprints(base)
    seed_all(2026)
    loader=make_loader(PairedDataset(base['manifests']['train'],base,train=True),base,True)
    opt,sar,label,_=next(iter(loader))
    opt,sar,label=[x.cuda() for x in (opt,sar,label)]
    baseline=None;cases=[]
    for method in METHODS:
        seed_all(2026);cfg=dict(base,method=method,seed=2026,init_seed=2026);validate_config(cfg)
        model=BenchmarkModel(cfg)
        digests={name:state_digest(getattr(model,name)) for name in ('opt_encoder','sar_encoder','head')}
        if baseline is None:baseline=digests
        assert baseline==digests,'Encoder/head initialization varies across methods'
        fusion=model.fusions['2'];params=sum(p.numel() for p in fusion.parameters())
        if method=='esanet_se':assert params==16928
        if method=='phfnet_amf':assert params==131584
        spec=fusion.specification()
        model=model.cuda().train();optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale'])
        # Verify correction outputs cannot leak into the next encoder stage.
        hook_state={};handles=[]
        def keep_input(module,args):hook_state['corrected_input']=args[0].detach().clone()
        def keep_original(module,args,output):hook_state['original']=output.detach().clone()
        handles.append(model.opt_encoder.stages[2].register_forward_hook(keep_original))
        handles.append(model.opt_encoder.stages[3].register_forward_pre_hook(keep_input))
        with torch.autocast('cuda',enabled=True):
            logits=model(opt,sar);loss=torch.nn.functional.cross_entropy(logits,label,ignore_index=255)+model.aux_loss
        assert logits.shape==(16,cfg['classes'],256,256) and torch.isfinite(loss)
        assert torch.equal(hook_state['original'],hook_state['corrected_input'])
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        bad=[n for n,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad,method+': '+str(bad)
        unused=[n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert all(method=='iaff' and '.global_att2.' in n for n in unused),unused
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
        oldscale=scaler.get_scale();scaler.step(optimizer);scaler.update()
        assert scaler.get_scale()>=oldscale,'AMP skipped the smoke update'
        for h in handles:h.remove()
        cases.append({'method':method,'fusion_parameters':params,'module_spec':spec,'train_step_loss':float(loss.detach()),'batch':16,'crop':256,'amp':True,'unused':unused,'feedback_disabled_verified':True,'optimizer_step':True})
        print(method,'real train batch AMP step passed; fusion params',params,flush=True)
        del model,optimizer,scaler,fusion,loss,logits,hook_state,handles
        gc.collect();torch.cuda.empty_cache()
    out={'status':'PASS','dataset':base['dataset'],'config_controls':{k:base.get(k) for k in CONTROLS},'scope':'Configured dataset training split only, one AMP step per configuration; not new experiment scores',
         'source_lock':source_lock(),'common_initialization':baseline,'split_audit':audit,'fingerprints':fingerprints,'cases':cases}
    filename='execution_readiness.json' if base['dataset']=='PIE-RGB-SAR' else 'whu_execution_readiness.json'
    path=ROOT/'reports/nine_config_setup'/filename;path.write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
