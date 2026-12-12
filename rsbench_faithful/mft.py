"""MFT auxiliary-observation CLS: direct64 classifier and exact sliding queries.

Sliding repeats the entire host for each raw-image context. It does not pretend
that shared full-image features are equivalent to independently encoded patches.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_mechanism.query import MFTQuerySchedule

class MFTFaithful(nn.Module):
    def __init__(self,classes,cfg=None,sliding=False):
        super().__init__();cfg=dict(cfg or {})
        self.patch_size=int(cfg.get('query_patch_size',cfg.get('image_size',256)))
        self.chunk_size=int(cfg.get('query_chunk_size',4));self.sliding=sliding
        if self.patch_size<64 or self.patch_size%32 or self.chunk_size<1:
            raise ValueError('Nondegenerate tokenizer requires patch multiple32 >=64 and positive chunk')
        self.query=MFTQuerySchedule([64,128,256,512])
        self.query.cls_project=nn.Identity()
        self.classifier=nn.Linear(64,classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.normal_(self.classifier.bias,std=1e-6)
        self.metadata={'source':'SHA-checked MFT channel-tokenization notebook',
            'preserved':['4 learned optical tokens','1 observation-dependent auxiliary CLS','64D 8-head 2-block original mCrossPA including unusual projections and broadcast residual','direct64-to-K classifier'],
            'adaptations':['HSI Conv3D/HetConv and auxiliary CNN replaced by standard dualR18','C4 independent512-to64 projections',
                'raw context '+str(self.patch_size)+' instead of original11; C4 token grid '+str(self.patch_size//32)],
            'incompatibilities':['RGB cannot reproduce HSI spectral convolution','11raw-pixel patch collapses standardR18 C4 to1x1; rejected',
                'interpolation or CLS broadcast is not dense MFT'],
            'readout':'independent full-host patch per pixel' if sliding else 'sampled patch centers',
            'padding':'replicate within supplied tile only','query_patch_size':self.patch_size,'query_chunk_size':self.chunk_size,
            'fusion_initialization':'source token initialization; source Xavier_uniform classifier weight and normal1e-6 bias; newly initialized host projections; no trained fusion weights claimed',
            'native_accuracy_reproduced':False}
    def _patch(self,encoders,a,b):
        if a.shape[-2:]!=(self.patch_size,self.patch_size):raise ValueError('MFT patch context differs from registered size')
        a=encoders.opt.stem(a);b=encoders.sar.stem(b)
        for left,right in zip(encoders.opt.stages,encoders.sar.stages):a=left(a);b=right(b)
        if a.shape[-2]*a.shape[-1]<2:raise ValueError('Degenerate single spatial token')
        return self.classifier(self.query.classification_readout([a]*4,[b]*4))
    def forward(self,encoders,optical,sar):
        if not self.sliding:return self._patch(encoders,optical,sar)
        if self.training:
            raise ValueError('Exact dense sliding is inference-only; train the shared mft_patch_r18 classifier with registered sampled centers')
        h,w=optical.shape[-2:];before=self.patch_size//2;after=self.patch_size-1-before
        outputs=[]
        # Keep batchnorm in evaluation mode, matching independent patch inference.
        if encoders.training:raise ValueError('Sliding inference requires model.eval()')
        for batch in range(len(optical)):
            a=F.pad(optical[batch:batch+1],(before,after,before,after),mode='replicate')
            b=F.pad(sar[batch:batch+1],(before,after,before,after),mode='replicate')
            values=[]
            for start in range(0,h*w,self.chunk_size):
                coords=[divmod(k,w) for k in range(start,min(start+self.chunk_size,h*w))]
                aa=torch.cat([a[...,y:y+self.patch_size,x:x+self.patch_size] for y,x in coords])
                bb=torch.cat([b[...,y:y+self.patch_size,x:x+self.patch_size] for y,x in coords])
                values.append(self._patch(encoders,aa,bb))
            outputs.append(torch.cat(values).T.reshape(1,-1,h,w))
        return torch.cat(outputs)

