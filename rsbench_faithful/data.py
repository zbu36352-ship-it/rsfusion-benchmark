"""Multiple raw-image query centers; deterministic grid evaluation, no cross-tile reads."""
import copy
import hashlib
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from rsbench.data import PairedDataset
from rsbench_mechanism.runtime import EpochDataset

class QueryCenters(Dataset):
    def __init__(self,base,cfg,split,epoch=0):
        self.base=base;self.cfg=cfg;self.split=split;self.epoch=epoch
        self.size=int(cfg['mechanism'].get('query_patch_size',cfg['train_crop']))
        self.count=int(cfg['query_sampling']['train_queries_per_tile'])
        self.stride=int(cfg['query_sampling']['eval_stride'])
        self.centers=None
        if split!='train':
            # Query locations depend only on dimensions, never on predictions.
            self.centers=[]
            for i in range(len(base)):
                _,_,target,_=base[i];h,w=target.shape
                self.centers.extend((i,y,x) for y in range(self.stride//2,h,self.stride) for x in range(self.stride//2,w,self.stride))
            if not self.centers:raise ValueError('Evaluation stride creates no registered centers')
    def __len__(self):return len(self.centers) if self.centers is not None else len(self.base)*self.count
    def __getitem__(self,index):
        if self.centers is not None:i,y,x=self.centers[index]
        else:i=index//self.count
        a,b,t,key=self.base[i]
        if self.centers is None:
            seed=int.from_bytes(hashlib.sha256(f'{self.cfg["seed"]}:{self.epoch}:{index}:query'.encode()).digest()[:8],'little')
            gen=torch.Generator().manual_seed(seed)
            valid=(t!=255).nonzero()
            if len(valid):y,x=valid[torch.randint(len(valid),(1,),generator=gen).item()].tolist()
            else:y,x=t.shape[0]//2,t.shape[1]//2
        before=self.size//2;after=self.size-1-before
        pad=(before,after,before,after)
        a=F.pad(a[None],pad,mode='replicate')[0,:,y:y+self.size,x:x+self.size]
        b=F.pad(b[None],pad,mode='replicate')[0,:,y:y+self.size,x:x+self.size]
        return a,b,t[y,x],f'{key}:query={y},{x}'

def make_loader(cfg,split,epoch=0):
    # Select centers on the full manifest tile. A prior random crop would
    # introduce artificial replicate boundaries and change train/eval context.
    base_cfg=copy.deepcopy(cfg)
    base_cfg['train_crop']=None
    base=EpochDataset(PairedDataset(cfg['manifests'][split],base_cfg,train=split=='train'),int(cfg['seed']),'segmentation',epoch)
    ds=QueryCenters(base,cfg,split,epoch)
    gen=torch.Generator().manual_seed(int(cfg['seed'])+7919*epoch+(0 if split=='train' else 1000000))
    return DataLoader(ds,batch_size=int(cfg.get('microbatch',2)) if split=='train' else int(cfg.get('eval_batch_size',1)),
        shuffle=split=='train',num_workers=int(cfg.get('workers',0)),generator=gen,persistent_workers=False)

