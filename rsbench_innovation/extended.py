"""Source-pinned fusion transfers into dual R18 and the common FPN64."""
import ast
import copy
import functools
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from rsbench_innovation.pyramid import _host_features

ROOT=Path(__file__).resolve().parents[1]
WIDTHS=(64,128,256,512)
MANIFEST_SHA='87e8011d19c403c27a82993a6373c3a031d43f3b5e8df4e5a7bb7dd77e3d0a61'

def source(key,rel):
    path=ROOT/'third_party_innovation/added_sources_20261024.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MANIFEST_SHA:
        raise RuntimeError('Added source manifest SHA mismatch')
    record=json.loads(path.read_text())[key]
    raw=(ROOT/'third_party_innovation'/key/rel).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=record['files'][rel]:
        raise RuntimeError('Fusion source SHA mismatch: '+key+'/'+rel)
    return raw.decode('utf-8-sig'),record

def declarations(key,rel,names,env):
    text,record=source(key,rel)
    nodes=[n for n in ast.parse(text).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing pinned declarations')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),key+'/'+rel,'exec'),env)
    return env,record

def _base():return dict(torch=torch,nn=nn,F=F)

@functools.lru_cache(None)
def mca_source():
    env,record=declarations('solc','models/MCANet/mcam.py',{'MCAM'},_base())
    return env['MCAM'],record

class ChunkedMCAM(nn.Module):
    """Partition query rows, keep all keys and exact source attention algebra."""
    def __init__(self,channels,chunk=128):
        super().__init__();klass,_=mca_source();self.native=klass(channels)
        self.chunk=chunk
    @staticmethod
    def attend(qs,qo,ks,ko,vs,vo):
        joint=torch.softmax(qs@ks,dim=-1)*torch.softmax(qo@ko,dim=-1)
        return (joint@vs)*(joint@vo)
    def forward(self,sar,opt):
        n=self.native;b,_,h,w=sar.shape
        def value(layer,x):return layer(x).flatten(2).transpose(1,2)
        vs,vo=value(n.g_sar,sar),value(n.g_opt,opt)
        qs,qo=value(n.theta_sar,sar),value(n.theta_opt,opt)
        ks,ko=n.phi_sar(sar).flatten(2),n.phi_opt(opt).flatten(2)
        rows=[]
        for start in range(0,h*w,self.chunk):
            args=(qs[:,start:start+self.chunk],qo[:,start:start+self.chunk],ks,ko,vs,vo)
            rows.append(checkpoint(self.attend,*args,use_reentrant=False) if self.training and torch.is_grad_enabled() else self.attend(*args))
        y=torch.cat(rows,1).transpose(1,2).reshape(b,n.inter_channels,h,w)
        return n.W(y)

class MCAInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();_,record=mca_source()
        self.attention=nn.ModuleList([ChunkedMCAM(64),ChunkedMCAM(512)])
        self.readout=nn.ModuleList([nn.Conv2d(3*c,c,1) for c in (64,512)])
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'MCANet-unofficial-MCAM-low-high-R18-FPN64-adapt',
          'source_identity':record,'paper':'https://doi.org/10.1016/j.jag.2021.102638',
          'retained':['independent dual-stream host','low/high full-spatial MCAM','product of modality self-attention maps; separate value aggregation then product'],
          'adapters':['MCAM at C1/C4 widths64/512; concat two modalities and MCAM then1x1 readout','C2/C3 mean readouts; common FPN multiscale integration','query-row chunk128 with activation recomputation preserves all keys and attention algebra'],
          'excluded':['original RGBN input and encoder','ASPP and original segmentation decoder'],
          'limitations':['SOLC explicitly labels MCANet unofficial; not verified author-source reproduction','SOLC full model comments out MCAM; this explicitly enables standalone MCAM','Ray010221 axis-only square attention is not used','low-high integration moved into common pyramid; not original whole model'],
          'scope':'named unofficial-reference fusion mechanism transfer'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        a,b=_host_features(encoders.opt,optical),_host_features(encoders.sar,sar)
        out=[(x+y)/2 for x,y in zip(a,b)]
        for j,i in enumerate((0,3)):
            z=self.attention[j](b[i],a[i]);out[i]=self.readout[j](torch.cat([a[i],b[i],z],1))
        return out

@functools.lru_cache(None)
def ref_source():
    from rsbench_mechanism.dependencies import activate_project_dependencies
    activate_project_dependencies()
    import selective_scan_cuda_core
    from einops import rearrange,repeat
    from timm.layers import DropPath,trunc_normal_
    import torch.utils.checkpoint as torch_checkpoint
    names={'CrossScan','CrossMerge','CrossScan_Ab_1direction','CrossMerge_Ab_1direction',
       'CrossScan_Ab_2direction','CrossMerge_Ab_2direction','SelectiveScanMamba','SelectiveScanCore','SelectiveScanOflex',
       'cross_selective_scan','Linear2d','LayerNorm2d','PatchMerging2D','Permute','Mlp','gMlp','SS2D','VSSBlock'}
    env=dict(**_base(),math=math,partial=functools.partial,Optional=Optional,Callable=Callable,Any=Any,
             rearrange=rearrange,repeat=repeat,DropPath=DropPath,trunc_normal_=trunc_normal_,
             checkpoint=torch_checkpoint,selective_scan_cuda_core=selective_scan_cuda_core)
    triton_text,_=source('refnet','core/models/vmamba/csm_triton.py')
    triton_env={'__name__':'_innovation_ref_triton'}
    exec(compile(triton_text,str(ROOT/'third_party_innovation/refnet/core/models/vmamba/csm_triton.py'),'exec'),triton_env)
    env.update({k:triton_env[k] for k in ('CrossScanTriton','CrossMergeTriton','CrossScanTriton1b1')})
    env,record=declarations('refnet','core/models/vmamba/vmamba.py',names,env)
    base,_=declarations('refnet','smp/base/modules.py',{'Conv2dReLU'},dict(**_base(),InPlaceABN=None))
    env['smp']=SimpleNamespace(base=SimpleNamespace(Conv2dReLU=base['Conv2dReLU']))
    env,_=declarations('refnet','core/models/hetero_cnn_mamba.py',{'DiffShareMamba','ResBlock'},env)
    config,_=source('refnet','core/models/vmamba/config.py')
    cfg={};exec(compile(config,'refnet/config.py','exec'),cfg)
    kwargs=copy.deepcopy(cfg['vssm_block_config'])
    kwargs['forward_type']='v2noz';kwargs['use_checkpoint']=True
    return SimpleNamespace(**env,manifest=record,kwargs=kwargs)

class RefInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();src=ref_source();width=128;self._vss_type=src.VSSBlock
        self.opt_project=nn.ModuleList(nn.Conv2d(c,width,1,bias=False) for c in WIDTHS)
        self.sar_project=nn.ModuleList(nn.Conv2d(c,width,1,bias=False) for c in WIDTHS)
        self.mdf=nn.ModuleList(src.DiffShareMamba(width,return_feat=True,**src.kwargs) for _ in WIDTHS)
        def vss():
            return nn.Sequential(src.Permute(0,2,3,1),src.VSSBlock(hidden_dim=width,drop_path=.1,**src.kwargs),src.Permute(0,3,1,2))
        self.refine=nn.ModuleList(vss() for _ in WIDTHS)
        self.opt_specific=nn.ModuleList(src.ResBlock(width,width) for _ in WIDTHS)
        self.sar_specific=nn.ModuleList(src.ResBlock(width,width) for _ in WIDTHS)
        self.smooth=nn.ModuleList(src.ResBlock(width,width) for _ in range(3))
        self.opt_smooth=nn.ModuleList(src.ResBlock(width,width) for _ in range(3))
        self.sar_smooth=nn.ModuleList(src.ResBlock(width,width) for _ in range(3))
        self.output_project=nn.ModuleList(nn.Conv2d(width,c,1) for c in WIDTHS)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'REF-Net-MDF-VSS-MSIE-four-scale-R18-FPN64-adapt',
          'source_identity':src.manifest,'paper':'https://doi.org/10.1109/TGRS.2025.3591926',
          'retained':['source shared VSS for both modalities, difference VSS and residual smoothing','internal width128, d_state1, ratio2, MLP4, drop_path0.1','MDF top-down fused refinement and difference-guided MSIE modality paths','training-only MSIE auxiliary CE with source0.005 coefficient'],
          'adapters':['four host stages replace five source scales; no stride2 stem readout','host widths project to internal128 then output projections to64/128/256/512','same output projections and SAME FPN64 for main and both MSIE pyramids','v3noz/oflex explicitly replaced by source v2noz/core FP32 scan','source VSS activation checkpointing enabled; no batch splitting'],
          'excluded':['original dualR50 encoders','source class projections and five-scale spatial geometry'],
          'limitations':['innovative MDF/MSIE feature decoder paths retained before common FPN','FP32 core is mathematical scan backend adaptation, not oflex numerical/efficiency identity','requires verified CUDA selective_scan_core; CPU forward refuses fallback','four-scale shared-head supervision differs from original separate prediction heads'],
          'scope':'source innovation feature paths with disclosed host/head/backend adaptations'}
    def train(self,mode=True):
        super().train(mode)
        for layer in self.modules():
            if isinstance(layer,self._vss_type):layer.use_checkpoint=mode
        return self
    @staticmethod
    def upadd(previous,current):return current+F.interpolate(previous,size=current.shape[-2:],mode='bilinear',align_corners=False)
    def forward_features(self,encoders,optical,sar):
        if not optical.is_cuda:raise RuntimeError('REF-Net requires verified CUDA selective-scan core; no CPU fallback')
        self.regularizers={};self.training_auxiliaries={}
        a,b=_host_features(encoders.opt,optical),_host_features(encoders.sar,sar)
        out=[None]*4;left=[None]*4;right=[None]*4
        for i in (3,2,1,0):
            x,y=self.opt_project[i](a[i]),self.sar_project[i](b[i])
            with torch.autocast(optical.device.type,enabled=False):
                _,difference,z=self.mdf[i](x.float(),y.float());z=self.refine[i](z)
            if i<3:z=self.smooth[i](self.upadd(out[i+1],z))
            out[i]=z
            if self.training:
                u,v=self.opt_specific[i](x+difference),self.sar_specific[i](y+difference)
                if i<3:
                    u=self.opt_smooth[i](self.upadd(left[i+1],u));v=self.sar_smooth[i](self.upadd(right[i+1],v))
                left[i],right[i]=u,v
        result=[layer(x) for layer,x in zip(self.output_project,out)]
        if self.training:self.training_auxiliaries={key:[layer(x) for layer,x in zip(self.output_project,features)] for key,features in [('opt',left),('sar',right)]}
        return result

@functools.lru_cache(None)
def whf_source():
    env,record=declarations('whfnet','mmseg/models/backbones/whfnet.py',
       {'FreqEncoderBlock','SpatialFrequencyFusionModule','CrossModalInteractor'},_base())
    import numpy as np
    import pywt
    wave,_=declarations('whfnet','mmseg/models/utils/wave_utils.py',
       {'channel_normalize','wavelet_transform_chan'},dict(np=np,pywt=pywt,torch=torch))
    return SimpleNamespace(**env,wave=wave['wavelet_transform_chan'],manifest=record)

class WHFInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();src=whf_source()
        self.frequency=nn.ModuleList([src.FreqEncoderBlock(c,out_channels=list(WIDTHS),out_indices=[0,1,2,3]) for c in (3,1)])
        self.interactors=nn.ModuleList([src.CrossModalInteractor(c,c) for c in WIDTHS])
        self.wave=src.wave;self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'WHFNet-source-CMI-SFFM-dualR18-FPN64-adapt',
          'source_identity':src.manifest,'paper':'https://doi.org/10.1109/TGRS.2026.3662689',
          'retained':['source Haar DWT/IDWT high-frequency reconstruction and per-channel uint8 minmax','source SAR abs+log1p and optical nonlog paths','two trainable frequency encoders, four source CMI/SFFM, difference attention, residuals and sum'],
          'adapters':['frequency encoder inputs3/1 replace3/3; widths64/128/256/512','four CMI modality readouts supervised through SAME FPN64 with0.3 CE each'],
          'excluded':['heterogeneous Swin/ConvNeXt image encoders','UPerHead and ordinary0.4 intermediate auxiliary CE'],
          'limitations':['heterogeneous encoder contribution not retained','release structural constraint is modality auxiliary CE, not independently released structural-distance loss','release supervises deepest modality features with FCN heads; this uses four-level shared FPN','wavelet is nondifferentiable CPU PyWavelets plus uint8 quantization as released; included in forward costs','wavelet operates on benchmark normalized inputs'],
          'scope':'source fusion functions and explicit common-head training adaptation'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        with torch.autocast(optical.device.type,enabled=False):
            _,ao=self.wave(optical.detach().float(),log_transform=False)
            _,bs=self.wave(sar.detach().float(),log_transform=True)
        af,bf=self.frequency[0](ao),self.frequency[1](bs)
        a,b=_host_features(encoders.opt,optical),_host_features(encoders.sar,sar)
        out=[];left=[];right=[]
        for layer,x,y,u,v in zip(self.interactors,a,b,af,bf):
            x,y,z=layer(u,x,v,y);left.append(x);right.append(y);out.append(z)
        if self.training:self.training_auxiliaries={'opt':left,'sar':right}
        return out
