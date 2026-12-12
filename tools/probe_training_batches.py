"""Bounded training-throughput probes; no real labels, no accuracy tuning."""
import argparse,gc,time,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from rsbench.model import BenchmarkModel
from rsbench.data import write_json
from run import environment,seed_all


def probe(method,batch,size):
    cfg=dict(method=method,classes=6 if size==256 else 7,opt_channels=3,sar_channels=1,pretrained=False,
             fusion_stages=[2],feedback=False,seed=2026,init_seed=2026)
    seed_all(2026)
    model=BenchmarkModel(cfg).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    opt=torch.randn(batch,3,size,size,device='cuda')
    sar=torch.randn(batch,1,size,size,device='cuda')
    label=torch.randint(cfg['classes'],(batch,size,size),device='cuda')
    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            out=model(opt,sar);loss=F.cross_entropy(out,label)+model.aux_loss
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite probe loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update()
    for _ in range(3):step()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(8):step()
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    reserved=torch.cuda.max_memory_reserved()/2**20
    result=dict(method=method,batch=batch,size=size,images_per_second=batch*8/seconds,
                step_ms=seconds/8*1000,peak_allocated_MiB=peak,peak_reserved_MiB=reserved,
                status='PASS',warmup=3,repeats=8)
    del model,optimizer,scaler,opt,sar,label,step
    gc.collect();torch.cuda.empty_cache()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    if Path(args.output).exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    report={'scope':'Synthetic resident tensors, train forward+backward+clip+AdamW; excludes loader/H2D; short-run candidate assessment, not maximum batch or accuracy benchmark',
            'environment':environment(),'results':[]}
    for size,batches in [(256,[2,4,8,16,32]),(512,[2,4,8,16])]:
        for method in ['concat','aff','iaff','cmx','asanet','pad']:
            previous=None
            for batch in batches:
                # Conservative exclusion avoids exhausting WSL/desktop memory.
                # This is a margin policy, not a proof of maximum capacity.
                if previous and previous['peak_allocated_MiB']*batch/previous['batch']>6500:
                    report['results'].append(dict(method=method,size=size,batch=batch,status='SKIPPED_MARGIN_PREDICTION'))
                    break
                try:result=probe(method,batch,size)
                except torch.OutOfMemoryError:
                    result=dict(method=method,size=size,batch=batch,status='OOM')
                    gc.collect();torch.cuda.empty_cache()
                    report['results'].append(result);write_json(args.output,report)
                    print(result,flush=True);break
                report['results'].append(result);write_json(args.output,report)
                previous=result;print(json.dumps(result),flush=True)
    print('BATCH_PROBE_COMPLETE',flush=True)


if __name__=='__main__':main()
