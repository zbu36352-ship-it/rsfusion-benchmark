"""Sigma's CroMB, ConMB and full channel-aware feature decoder on unchanged dual R18."""
import ast
import functools
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any,Callable,Optional
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.checkpoint as torch_checkpoint
from .stage import guard
from .five_1031 import features
from .sigma_scan import cpu_scan

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'third_party_innovation/sigma'
MANIFEST_SHA='a1b5f069030561fb2221a9a36d2c9ccc293a51255c957cacbcbc936597d2c58d'
VARIANT='AUTHOR_CROMB_CONMB_CVSS12_R18_V1'
WIDTHS=(64,128,256,512)

def checked():
    raw=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Sigma source manifest changed')
    record=json.loads(raw)
    for rel,sha in record['files'].items():
        if hashlib.sha256((VENDOR/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Sigma source bytes changed: '+rel)
    return record

def declarations(rel,names,env):
    s=(VENDOR/rel).read_text();nodes=[n for n in ast.walk(ast.parse(s)) if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing Sigma declarations')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR/rel),'exec'),env)

def source():
    checked()
    from rsbench_mechanism.dependencies import activate_project_dependencies
    activate_project_dependencies()
    from einops import rearrange,repeat
    from timm.layers import DropPath,trunc_normal_
    import selective_scan_cuda_core
    env=dict(torch=torch,nn=nn,F=F,math=math,partial=functools.partial,Optional=Optional,Any=Any,Callable=Callable,
             rearrange=rearrange,repeat=repeat,DropPath=DropPath,trunc_normal_=trunc_normal_,checkpoint=torch_checkpoint,
             DEV=False,selective_scan_cuda=selective_scan_cuda_core)
    names={'SelectiveScan','CrossScan','CrossMerge','CrossScan_multimodal','CrossMerge_multimodal',
           'cross_selective_scan','cross_selective_scan_multimodal_k2','SS2D','ConMB_SS2D',
           'Cross_Mamba_Attention_SSM','CrossMambaFusion_SS2D_SSM','CrossMambaFusionBlock',
           'ConcatMambaFusionBlock','ChannelAttention','ChannelAttentionBlock','CVSSDecoderBlock'}
    declarations('models/encoders/vmamba.py',names,env)
    native=env['SelectiveScan']
    def dispatch(u,delta,A,B,C,D=None,delta_bias=None,delta_softplus=True,nrows=1):
        if D is None or delta_bias is None:raise ValueError('Sigma registered scans require explicit D and dt bias')
        if u.device.type=='cuda':return native.apply(u,delta,A,B,C,D,delta_bias,delta_softplus,nrows)
        if u.device.type!='cpu':raise ValueError('Registered Sigma backends: CPU reference / CUDA core')
        with torch.autocast('cpu',enabled=False):return cpu_scan(u,delta,A,B,C,D,delta_bias,delta_softplus)
    backend=SimpleNamespace(scan=dispatch,cuda_core=selective_scan_cuda_core)
    def scan(u,delta,A,B,C,D=None,delta_bias=None,delta_softplus=True,nrows=1):
        return backend.scan(u,delta,A,B,C,D,delta_bias,delta_softplus,nrows)
    env['SelectiveScan']=SimpleNamespace(apply=scan)
    # Released CroMB calls the other selective_scan interface: use the same recurrence/ABI.
    env['selective_scan_fn_v1']=scan
    declarations('models/decoders/MambaDecoder.py',{'PatchExpand','UpsampleExpand','Mamba_up'},env)
    return SimpleNamespace(**env,backend=backend)

class SigmaInnovation(nn.Module):
    def __init__(self,classes,options,widths=WIDTHS):
        super().__init__();s=source();self.backend=s.backend;self.image_size=options['image_size']
        self.cross=nn.ModuleList(s.CrossMambaFusionBlock(hidden_dim=c,mlp_ratio=0,d_state=4) for c in widths)
        self.concat=nn.ModuleList(s.ConcatMambaFusionBlock(hidden_dim=c,mlp_ratio=0,d_state=4) for c in widths)
        side=self.image_size
        self.expand=s.PatchExpand((side//32,side//32),widths[3],dim_scale=2)
        dpr=torch.linspace(0,.1,16).tolist()
        self.decoder=nn.ModuleList(s.Mamba_up(dim=c,input_resolution=(side//stride,side//stride),depth=4,
             drop_path=dpr[start:start+4],norm_layer=nn.LayerNorm,upsample=s.PatchExpand if stride>4 else None)
             for c,stride,start in ((widths[2],16,8),(widths[1],8,4),(widths[0],4,0)))
        self.norm=nn.LayerNorm(widths[0]);self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'Sigma','fusion_variant':VARIANT,'source_identity':checked(),
            'retained':['four CroMB exchanging modality C readout matrices, own u/delta/A/B/D, shared depthwise conv','four ConMB forward/reverse concatenated-modality length2HW scan, cross SE and residual sum','all twelve channel-aware VSS decoder blocks in three top-down groups, native patch expand/decode skips and learned residual scales'],
            'adapters':['shared pretrained VMamba replaced by independent standard R18; host widths64/128/256/512 instead of96/192/384/768','four pre-upsampling decoder states plus deep fusion form public four-scale pyramid for exact common FPN64','all fusion/decoder weights scratch; no extra VMamba pretraining','activation checkpointing preserves sequence and batch16; CPU chunk-recomputed reference and shared CUDA core with source recurrence'],
            'excluded':['native shared encoder/weight tying, VMamba pretraining and its VSS encoder blocks','ordinary final full-size upsampling/class projection and optional deep supervision'],
            'scope':'fusion and channel-aware feature decoder transfer, not native Sigma whole network reproduction',
            'original_whole_model_equivalence':False,'host_widths':list(widths),'host_strides':[4,8,16,32],
            'scan_precision':'native FP32 selective scan; projection follows common AMP policy',
            'extra_training_cost':'checkpoint recomputation; recorded separately from inference cost'}
    def run_block(self,block,*args):
        return torch_checkpoint.checkpoint(block,*args,use_reentrant=False) if self.training and torch.is_grad_enabled() else block(*args)
    def forward_features(self,encoders,a,b):
        guard(encoders,a,b,self.image_size,self.training);self.regularizers={};self.training_auxiliaries={}
        left,right=features(encoders,a,b);fused=[]
        for x,y,cross,concat in zip(left,right,self.cross,self.concat):
            x,y=self.run_block(cross,x.permute(0,2,3,1).contiguous(),y.permute(0,2,3,1).contiguous())
            fused.append(self.run_block(concat,x,y))
        # No encoder feedback exists in released dual_vmamba; do not invent it.
        out=[None,None,None,fused[3].permute(0,3,1,2).contiguous()]
        z=self.expand(fused[3])
        for level,group in zip((2,1,0),self.decoder):
            z=F.interpolate(z.permute(0,3,1,2),size=fused[level].shape[1:3],mode='bilinear',align_corners=False).permute(0,2,3,1).contiguous()
            z=z+fused[level]
            for block in group.blocks:z=self.run_block(block,z)
            if level==0:z=self.norm(z)
            out[level]=z.permute(0,3,1,2).contiguous()
            if group.upsample is not None:z=group.upsample(z)
        return out
