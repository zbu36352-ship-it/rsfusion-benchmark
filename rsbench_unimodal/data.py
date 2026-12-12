"""Read only the selected modality and label; preserve common augmentation RNG."""
import numpy as np
import torch
from torch.utils.data import Dataset
from rsbench.data import read_manifest, read_image

class SingleModalDataset(Dataset):
    def __init__(self,manifest,cfg,train=False):
        self.rows=read_manifest(manifest)
        self.cfg=cfg
        self.train=train
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        cfg=self.cfg
        row=self.rows[index]
        key='opt' if cfg['input_modality']=='rgb' else 'sar'
        image=read_image(row[key])
        raw=read_image(row['label'])
        if raw.shape[-1]!=1 or image.shape[:2]!=raw.shape[:2]:
            raise ValueError('Unaligned selected input/label')
        if image.shape[-1]!=cfg[key+'_channels']:
            raise ValueError('Wrong selected input channels')
        raw=raw[...,0].astype(np.int64)
        label=np.full(raw.shape,-1,dtype=np.int64)
        for value,target in cfg['label_map'].items():
            label[raw==int(value)]=int(target)
        if (label<0).any() or ((label!=255)&(label>=cfg['classes'])).any():
            raise ValueError('Unmapped or out-of-range labels')
        if self.train:
            crop=cfg['train_crop']
            h,w=label.shape
            if min(h,w)<crop:
                raise ValueError('Crop exceeds sample')
            top=torch.randint(h-crop+1,()).item()
            left=torch.randint(w-crop+1,()).item()
            image=image[top:top+crop,left:left+crop]
            label=label[top:top+crop,left:left+crop]
            for axis in (0,1):
                if torch.rand(()).item()<.5:
                    image,label=np.flip(image,axis),np.flip(label,axis)
        norm=cfg['normalization'][key]
        x=torch.from_numpy(np.array(image.transpose(2,0,1),copy=True,order='C')).float()
        mean,std=(torch.tensor(norm[k],dtype=torch.float32)[:,None,None] for k in ('mean','std'))
        if float(norm['scale'])<=0 or (std<=0).any() or len(mean)!=len(x) or len(std)!=len(x):
            raise ValueError('Invalid normalization')
        x=(x/float(norm['scale'])-mean)/std
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite selected input')
        # Compatibility slots only. The unused modality is never read or encoded.
        h,w=label.shape
        a,b=(x,torch.zeros(1,h,w)) if key=='opt' else (torch.zeros(3,h,w),x)
        return a,b,torch.from_numpy(np.ascontiguousarray(label)),row['id']
