import sys,json,torch,yaml
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rsbench_innovation import runtime as rt
from rsbench_innovation.model import build
from rsbench_innovation.extended import ChunkedMCAM
root=Path(__file__).resolve().parents[1]
r=root/'runs/innovation_whu_selected7_seed100_b16_serial_20261025_224654_3460005/full/mcanet_r18_fpn64'
cfg=yaml.safe_load((r.parent.parent/'locked_configs/mcanet_r18_fpn64_seed100.yaml').read_text())
torch.set_num_threads(2)
rt.seed_all(cfg['seed']);model=build(cfg).cuda()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:(1-min(step,28000)/28000)**.9)
scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale'])
s=rt.load_checkpoint(r/'last.pt',model,opt,sched,scaler,json.loads((r/'locks.json').read_text()),torch.device('cuda'))
original=ChunkedMCAM.attend
calls=0
def attend(qs,qo,ks,ko,vs,vo):
    global calls
    calls+=1
    for name,q,k in [('sar',qs,ks),('opt',qo,ko)]:
        scores=q@k
        if not torch.isfinite(scores).all():
            print('NONFINITE_ATTENTION_SCORES',name,'call',calls,'qmax',q.abs().max().item(),'kmax',k.abs().max().item(),'dtype',scores.dtype,flush=True)
            with torch.autocast('cuda',enabled=False):
                fp=q.float()@k.float()
            print('FP32_SCORES_FINITE',torch.isfinite(fp).all().item(),'max',fp.abs().max().item(),flush=True)
            raise FloatingPointError('Located nonfinite MCAM attention scores')
    z=original(qs,qo,ks,ko,vs,vo)
    if not torch.isfinite(z).all():raise FloatingPointError('Located nonfinite MCAM value product')
    return z
ChunkedMCAM.attend=staticmethod(attend)
print('Replaying epoch',s['epoch_completed']+2,'without saving or modifying original run',flush=True)
print(rt.train_epoch(cfg,model,rt.make_loader(cfg,'train',s['epoch_completed']+1),opt,sched,scaler),flush=True)
