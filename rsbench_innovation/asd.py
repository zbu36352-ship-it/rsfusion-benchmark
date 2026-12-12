"""ASD author-core transfer."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .stage import guard
WIDTHS=(64,128,256,512)
VENDOR=Path(__file__).resolve().parents[1]/'third_party_innovation/asd'
MANIFEST_SHA='c8d13a2e07970d096d1fd5dd1300ac1f287785ab02b57fdf17590b485e6027d7'


def provenance():
    raw=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA:raise RuntimeError('ASD manifest changed')
    m=json.loads(raw)
    for rel,sha in m['asd']['files'].items():
        if hashlib.sha256((VENDOR/'asd'/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('ASD source changed: '+rel)
    return m


def author_core():
    m=provenance();env=dict(torch=torch,nn=nn)
    for rel,names in [('sacm.py',{'CA_layer','ChannelShuffle','SACM'}),('sdm.py',{'SDA'})]:
        tree=ast.parse((VENDOR/'asd'/rel).read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
        if {n.name for n in nodes}!=names:raise RuntimeError('ASD source declarations missing')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR/'asd'/rel),'exec'),env)
    return SimpleNamespace(**env)


class ASDInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();self.image_size=options['image_size'];s=author_core()
        channels=(64,*WIDTHS);strides=(2,4,8,16,32)
        self.fusions=nn.ModuleList(s.SACM(c,self.image_size//stride) for c,stride in zip(channels,strides))
        # These declared parameters are not read anywhere by released SACM.forward.
        for fusion in self.fusions:del fusion.gama1;del fusion.gama2
        self.alignment=s.SDA(kernel_mul=2.,kernel_num=3)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'ASD-author-SACM5-SDA-R18-FPN64-transfer','source_identity':provenance()['asd'],
          'preserved_innovations':['five spatial-aware circular fusion+channel reweight readouts; full-height/full-width depthwise kernels, circular concatenation, group2 channel shuffle, residuals','author CA: GAP, reduction16, two bias-free1x1/BN layers, Hardswish/Hardsigmoid; residual z+CA(z)','SDA three-Gaussian biased MMD with detached data-derived bandwidth, coefficient1 from Eq7; training only'],
          'added_interfaces':['prepool stem stride2 and C1..C4 map native five readouts; stem fusion avgpool2 added to C1 to retain all five paths through common four-scale FPN','R101 host channels replaced by64/64/128/256/512; circular kernels128/64/32/16/8 for registered256','highest raw host features flatten to Bx(C*H*W), not global-average features or sampled pixels, before source SDA; RKHS Gaussian is the shared latent map','sdm.py missing torch/nn imports supplied by isolated loader; remove two never-executed gamma declarations'],
          'incompatibilities':['no native decoder/classifier or R101 representations; five-to-four output geometry is explicit','full model training wrapper and exact SDA feature vectorization not released: per-image flattening is a declared adapter choice','original ordinary Dice removed under common main-CE policy; main CE+SDA retained','SDA FP32 local island avoids AMP distance overflow; all-identical zero-bandwidth input returns differentiable zero','no verified fused-output feedback in source SACM; no encoder feedback invented'],
          'regularizer_policy':'training CE + 1*SDA; sample-normalized batch MMD; no ordinary Dice',
          'host_widths':list(WIDTHS),'fusion_interface_widths':list(WIDTHS),'original_whole_model_equivalence':False,'ordinary_author_heads_instantiated':False,'scope':'source-pinned core with explicit stem/readout/SDA interface adaptation'}
    @staticmethod
    def prepool(host,x):return host.stem[2](host.stem[1](host.stem[0](x)))
    def sda(self,a,b):
        with torch.autocast(a.device.type,enabled=False):
            a,b=a.float().flatten(1),b.float().flatten(1)
            total=torch.cat([a,b],0)
            if bool((total==total[0:1]).all()):return (a.sum()+b.sum())*0
            return self.alignment(a,b)
    def forward_features(self,encoders,optical,sar):
        guard(encoders,optical,sar,self.image_size,self.training);self.regularizers={}
        a,b=self.prepool(encoders.opt,optical),self.prepool(encoders.sar,sar)
        stem=self.fusions[0](a,b)
        a,b=encoders.opt.stem[3](a),encoders.sar.stem[3](b);out=[]
        for i,(sa,sb,fuse) in enumerate(zip(encoders.opt.stages,encoders.sar.stages,self.fusions[1:])):
            a,b=sa(a),sb(b);out.append(fuse(a,b))
        out[0]=out[0]+F.avg_pool2d(stem,2,2)
        if self.training:self.regularizers={'semantic_distribution_alignment':self.sda(a,b)}
        return out


