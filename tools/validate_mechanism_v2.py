"""Real-data structural/optimizer smoke checks, never ranked experiments."""
from pathlib import Path
import gc,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,yaml
from rsbench_mechanism_v2.model import build
from rsbench_mechanism_v2.runtime import data_identity,make_loader,seed_all,source_lock,write_json

torch.set_num_threads(2)
OUT=ROOT/'reports/mechanism_v2/real_batch_validation.json'
plan=json.loads((ROOT/'reports/mechanism_v2/plan.json').read_text())
jobs=[j for j in plan['jobs'] if j['seed']==2026]
source=source_lock();data={};batches={};records=[]
for dataset in ('pie','whu'):
    cfg=yaml.safe_load((ROOT/f'configs/mechanism_v2/swin_t/{dataset}/mean_seed2026.yaml').read_text())
    print('VERIFY_DATA',dataset,flush=True);data[dataset]=data_identity(cfg)
    for batch_size in (2,4):
        cfg.update(workers=0,microbatch=batch_size)
        batches[dataset,batch_size]=next(iter(make_loader(cfg,'train',0)))

for job in jobs:
    cfg=yaml.safe_load((ROOT/job['config']).read_text())
    record={k:job[k] for k in ('backbone','dataset','case','method','seed')}
    record.update(scope='REAL_BATCH_FP16_AMP_FORWARD_BACKWARD_ONE_ADAMW_UPDATE',ranking_eligible=False,
        physical_batch=cfg['microbatch'],crop=cfg['train_crop'],not_accumulated_training=True)
    model=optimizer=logits=loss=a=b=target=scaler=None
    try:
        seed_all(cfg['seed'])
        a,b,target,ids=batches[job['dataset'],cfg['microbatch']]
        a,b,target=a.cuda(),b.cuda(),target.cuda()
        model=build(cfg).cuda().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale'])
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(a,b);loss=model.loss_from_logits(logits,target)
        assert logits.argmax(1).shape==target.shape and torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        grads=[p for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(p.grad).all() for p in grads)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'])
        before=scaler.get_scale();scaler.step(optimizer);scaler.update()
        assert scaler.get_scale()>=before,'AMP skipped validation update'
        record.update(status='PASS',loss=float(loss.detach()),extra_objective=float(model.aux_loss.detach()),
            diagnostic_gradient_parameter_numel=sum(p.numel() for p in grads),
            gradient_scope='single observed batch, not general active parameter count',
            output_shape=list(logits.shape),sample_ids=list(ids),identity=model.identity,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    except Exception as exc:
        record.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    records.append(record)
    write_json(OUT,dict(scope='structural validation only; not convergence or fairness proof',source=source,data=data,records=records))
    print('CHECK',job['backbone'],job['dataset'],job['case'],record['status'],record.get('error',''),flush=True)
    model=optimizer=logits=loss=a=b=target=scaler=None
    if 'grads' in globals():grads=None
    gc.collect();torch.cuda.empty_cache()

# WHU official validation images are 512 square; cover every method identity.
for backbone in ('swin_t','resnet18'):
    seen=set()
    for job in jobs:
        if job['backbone']!=backbone or job['dataset']!='whu' or job['method'] in seen:continue
        seen.add(job['method'])
        cfg=yaml.safe_load((ROOT/job['config']).read_text());cfg['workers']=0
        record=dict(backbone=backbone,dataset='whu',case=job['case'],scope='REAL_VALIDATION_IMAGE_512_FORWARD',ranking_eligible=False)
        model=logits=a=b=target=None
        try:
            a,b,target,ids=next(iter(make_loader(cfg,'val',0)))
            a,b,target=a.cuda(),b.cuda(),target.cuda()
            model=build(cfg).cuda().eval()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):logits=model(a,b)
            assert tuple(logits.shape)==(1,7,512,512) and torch.isfinite(logits).all()
            record.update(status='PASS',output_shape=list(logits.shape),sample_ids=list(ids))
        except Exception as exc:record.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
        records.append(record);print('CHECK512',backbone,job['case'],record['status'],record.get('error',''),flush=True)
        model=logits=a=b=target=None;gc.collect();torch.cuda.empty_cache()
        write_json(OUT,dict(scope='structural validation only',source=source,data=data,records=records))

assert source_lock()==source,'Source changed during matrix verification'
for dataset in data:
    cfg=yaml.safe_load((ROOT/f'configs/mechanism_v2/swin_t/{dataset}/mean_seed2026.yaml').read_text())
    assert data_identity(cfg)==data[dataset],'Data changed during matrix verification'
passed=sum(r['status']=='PASS' for r in records)
write_json(OUT,dict(scope='structural validation only; not convergence or fairness proof',source=source,data=data,
    completed=True,passed=passed,total=len(records),records=records))
print('COMPLETE',passed,'/',len(records),flush=True)
raise SystemExit(0 if passed==len(records) else 1)
