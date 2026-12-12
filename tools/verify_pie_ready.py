"""Real-data integration smoke test; never evaluate the reserved test set."""
import argparse
import gc
import hashlib
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader
from rsbench.data import PairedDataset,write_json
from rsbench.model import BenchmarkModel


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    cfg=yaml.safe_load(Path(args.config).read_text())
    train=PairedDataset(cfg['manifests']['train'],cfg,train=True)
    val=PairedDataset(cfg['manifests']['val'],cfg)
    torch.manual_seed(cfg['seed'])
    # Test the same worker loading path as training, without iterating an epoch.
    loader=DataLoader(train,batch_size=cfg['batch_size'],num_workers=cfg.get('workers',2),shuffle=False,
                      persistent_workers=cfg.get('persistent_workers',False))
    opt,sar,label,ids=next(iter(loader))
    opt,sar,label=(x.cuda() for x in (opt,sar,label))
    results=[]
    for method in ['concat','aff','iaff','cmx','asanet','pad']:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        current=dict(cfg,method=method)
        model=BenchmarkModel(current).cuda().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',init_scale=cfg.get('amp_init_scale',65536.0))
        with torch.autocast('cuda',enabled=cfg['amp']):
            logits=model(opt,sar)
            loss=F.cross_entropy(logits,label)+model.aux_loss
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite real-data loss')
        before=model.head.predict.weight.detach().clone()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update()
        if torch.equal(before,model.head.predict.weight):raise RuntimeError('Optimizer failed to update head')
        model.eval()
        a,b,target,_=val[0]
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):
            prediction=model(a.unsqueeze(0).cuda(),b.unsqueeze(0).cuda())
        if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite validation prediction')
        results.append({'method':method,'status':'PASS','training_steps':1,'loss':float(loss.detach()),
            'logits_shape':list(logits.shape),'validation_logits_shape':list(prediction.shape),
            'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20})
        print(results[-1],flush=True)
        del model,optimizer,scaler,logits,loss,prediction,before
        gc.collect()
    weights=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
    report={'status':'PASS','scope':'Integration smoke test, not benchmark accuracy or efficiency results',
            'pretrained':cfg['pretrained'],'input_shapes':[list(x.shape) for x in (opt,sar,label)],
            'train_sample_ids':list(ids),'data_workers':cfg.get('workers',2),'test_model_evaluation_performed':False,
            'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
            'weights_url':'https://download.pytorch.org/models/resnet18-f37072fd.pth','results':results}
    write_json(args.output,report)


if __name__=='__main__':main()
