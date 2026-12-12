"""Source-pinned fusion innovations for the fixed dual-R18/common-FPN64 track.

No original encoder, decoder, classifier, or ordinary auxiliary head is built.
The metadata explicitly separates paper equations, released code and CNN bridges.
"""
from __future__ import annotations
import ast
import functools
import hashlib
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.pyramid import DEPENDENCIES  # use existing pinned isolated dependencies
from einops import repeat
from einops.layers.torch import Rearrange
from timm.layers import to_2tuple

ROOT=Path(__file__).resolve().parents[1]
WIDTHS=(64,128,256,512)

def _checked(path, expected):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Fusion author source checksum mismatch: '+str(path))
    return path.read_text(encoding='utf8')

def _compile_nodes(text, names, namespace, filename):
    nodes=[node for node in ast.parse(text).body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names]
    if set(node.name for node in nodes)!=set(names):raise RuntimeError('Missing pinned author declaration')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(filename),'exec'),namespace)
    return namespace


def multisense_source():
    base=ROOT/'third_party_innovation/multisense'
    manifest=json.loads((base/'source_manifest.json').read_text())
    # Immutable expected manifest, not a freely editable trust root.
    if manifest['commit']!='00bbafb446f10213554810b38083a925ceea44d8':raise RuntimeError('Unexpected MultiSenseSeg version')
    expected={
      'model/multimodal_fuse/Head_layers.py':'e8957672853b580d7dfa82443b20cea279c1ba4c62c1bc448dc4f4d9ffd265ff',
      'model/decode_gate/decode_gate_layers.py':'8929dd5601ec37af6300ea3c1d62a13b81a825dc5617642bd4ad75e09ffff9ba',
      'model/decode_gate/Build_decode_gate.py':'cac0b6e1b113f9ff18b9aa22dfb9fb05d169b9826e04a17819dc57ce8f6fefb4'}
    ns={'torch':torch,'nn':nn,'F':F,'np':np,'repeat':repeat,'Rearrange':Rearrange,'to_2tuple':to_2tuple}
    text=_checked(base/'model/multimodal_fuse/Head_layers.py',expected['model/multimodal_fuse/Head_layers.py'])
    _compile_nodes(text,['creat_norm_layer','MSE','AMM','SE_channel_attention','CBAM_channel_attention'],ns,base/'Head_layers.py')
    dn={'torch':torch,'nn':nn,'F':F,'Rearrange':Rearrange}
    text=_checked(base/'model/decode_gate/decode_gate_layers.py',expected['model/decode_gate/decode_gate_layers.py'])
    _compile_nodes(text,['creat_norm_layer','Spatial_attention','Dw_spatial_attention','SE_channel_attention','CBAM_channel_attention'],dn,base/'decode_gate_layers.py')
    # The author decode gate combines high-resolution fused input and decoded
    # feature. Retain that feature gate, omit ONLY its classifier+final resize.
    text=_checked(base/'model/decode_gate/Build_decode_gate.py',expected['model/decode_gate/Build_decode_gate.py'])
    tree=ast.parse(text)
    gate=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Build_decode_gate')
    gate.name='SourceFeatureGate'
    init=next(n for n in gate.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    init.body=[n for n in init.body if not (
        isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='self' and t.attr=='out' for t in n.targets))]
    forward=next(n for n in gate.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    # Last operations are x=self.out(x), x=F.interpolate(...), return x.
    out_index=next(i for i,n in enumerate(forward.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='self' and n.value.func.attr=='out')
    forward.body=forward.body[:out_index]+[ast.Return(value=ast.Name(id='x',ctx=ast.Load()))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[gate],type_ignores=[])),str(base/'Build_decode_gate_feature_only.py'),'exec'),dn)
    return SimpleNamespace(MSE=ns['MSE'],AMM=ns['AMM'],FeatureGate=dn['SourceFeatureGate'],
                           manifest={'repo':manifest['repo'],'commit':manifest['commit'],'used_files_sha256':expected},
                           original_namespace=ns)


def moba_source():
    base=ROOT/'third_party_m/specialized'
    record=json.loads((base/'source_manifest.json').read_text())['mobanet']
    rel='Model/models/ImageEncoder/vit/peft_modules.py'
    path=base/'mobanet'/rel
    expected_commit='77b59b9ff2763ddc8d07065bb7547f23d292d391'
    expected_sha='3de6a0916a3feceafa8bfb6bbebca22c84f85ff529e13a8fef0d4b43e580f195'
    if record['commit']!=expected_commit or record['files_sha256'][rel]!=expected_sha:raise RuntimeError('Unexpected MoBaNet version')
    text=_checked(path,expected_sha)
    ns={'torch':torch,'nn':nn,'np':np,'random':random,'math':math}
    names=['Adapter','init_tfts','apply_tfts','CPIABlock','BoundaryAwareGatedFusionBlock',
           '_normalize_range','_sample_block_hw','_apply_local_mask','apply_mcrc_mask']
    _compile_nodes(text,names,ns,path)
    return SimpleNamespace(**{name:ns[name] for name in names},
        manifest={'repo':record['repo'],'commit':record['commit'],'file':rel,'sha256':record['files_sha256'][rel]})

def _tokens(x):return x.flatten(2).transpose(1,2)
def _map(x,h,w):return x.transpose(1,2).reshape(x.shape[0],x.shape[-1],h,w)

class MultiSenseInnovation(nn.Module):
    """MSE/AMM + high-resolution gate, with explicit dual-R18 bridge.

    Shared single-pipeline economy of the original method is INCOMPATIBLE with
    fixed two independent R18 encoders; this is a named mechanism adaptation.
    """
    def __init__(self,classes,options):
        super().__init__()
        source=multisense_source()
        self.experts=nn.ModuleList([source.MSE(3,32,n_group=2,use_pos=True,ratio=8),
                                    source.MSE(1,32,n_group=2,use_pos=True,ratio=8)])
        # Upstream uses an unregistered Python list of Parameters and a cached
        # CUDA device. Register these modality identities and follow input device.
        self.positions=nn.ParameterList([nn.Parameter(torch.tensor([math.cos(a*math.pi/180)],dtype=torch.float32)) for a in (0,67)])
        self.match=source.AMM(64,96,n_branch=2,offset_scale=8,patch_size=4,n_heads=4,fuse_drop=.1,qkv_bias=True)
        self.bypass=nn.Sequential(nn.Conv2d(64,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU())
        self.context_opt=nn.Conv2d(96,64,1,bias=False)
        self.context_sar=nn.Conv2d(96,64,1,bias=False)
        self.feature_gate=source.FeatureGate(in_chans=64,n_classes=classes,norm_layer='BN',act_layer=nn.ReLU,
                                           head_chans=32,chan_ratio=8,chan_attn_type='SE',en_chans=32)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={
          'method':'MultiSenseSeg-MSE-AMM-gate-dualR18-adapt',
          'source_identity':source.manifest,
          'paper':'https://doi.org/10.1109/TGRS.2024.3390750',
          'retained':['two native lightweight MSEs with modality positional scalars','native AMM grouped Q/K/V, channel cosine matching, complementary two-softmax, relative bias and residual','high-resolution bypass and native spatial+channel feature gate before common FPN'],
          'excluded':['original hierarchical-window feature pipeline','original neck and class projection','ordinary auxiliary segmentation head'],
          'adapters':['raw RGB3/SAR1 experts preserved; AMM stride4 96D output mapped by independent 1x1 96->64 and added to both standard stem outputs before Layer1','four host-stage means produce common pyramid','feature part of native decode gate relocated to C1 fused readout before common FPN64; bypass remains full resolution'],
          'limitations':['original single shared feature-extraction pipeline replaced by required independent dual R18; original computational economy and parameter sharing not retained','gate originally conditions decoded features; adapted gate conditions C1 feature instead, not equivalent decoder semantics','positional scalar list registered as ParameterList; author list is unregistered, explicit registration/device bug fix','fixed two modalities, no unverified arbitrary missing-modality guarantee'],
          'scope':'innovative feature mechanisms with disclosed topology adaptation; not full original MultiSenseSeg'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        pair=[expert(x,pos) for expert,x,pos in zip(self.experts,(optical,sar),self.positions)]
        matched,raw=self.match(torch.cat(pair,1));bypass=self.bypass(raw)
        a=encoders.opt.stem(optical)+self.context_opt(matched)
        b=encoders.sar.stem(sar)+self.context_sar(matched)
        pyramid=[]
        for sa,sb in zip(encoders.opt.stages,encoders.sar.stages):
            a,b=sa(a),sb(b);pyramid.append((a+b)/2)
        pyramid[0]=self.feature_gate(bypass,pyramid[0])
        return pyramid

class VirtualFusionStage(nn.Module):
    """Paper Sec3.3: concat(previous virtual, real A, real B)->residual+mean."""
    def __init__(self,previous,width,downsample):
        super().__init__()
        self.align=nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(previous,width,1,bias=False)) if downsample else nn.Identity()
        self.residual=nn.Sequential(nn.Conv2d(3*width,width,3,padding=1,bias=False),
                                    nn.BatchNorm2d(width),nn.ReLU())
    def forward(self,previous,a,b):
        previous=self.align(previous)
        if previous.shape!=a.shape or a.shape!=b.shape:raise ValueError('Virtual branch stage misalignment')
        return self.residual(torch.cat([previous,a,b],1))+(a+b)/2

class BeyondInnovation(nn.Module):
    """Explicit V-FuseNet variant only, not residual-correction late fusion."""
    def __init__(self,classes,options):
        super().__init__()
        self.virtual=nn.ModuleList([VirtualFusionStage(64 if i==0 else WIDTHS[i-1],c,i>0) for i,c in enumerate(WIDTHS)])
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={
          'method':'BeyondRGB-VFuseNet-topology-dualR18-adapt',
          'source_identity':{'paper':'https://arxiv.org/html/1711.08681v1#S3.SS3','version':'arXiv1711.08681v1','section':'3.3 Early fusion, Fig5b'},
          'retained':['symmetric third virtual fusion state','previous virtual state plus both real modality activations concatenate','learned convolutional residual added to mean of real modality features','four-stage recurrent virtual state readouts'],
          'excluded':['ordinary SegNet/VGG encoders and decoder','generic multi-scale prediction deep supervision','RC late-prediction-fusion alternative (different variant)'],
          'adapters':['virtual state initialized from average of standard post-pool stem outputs','four host stages replace five VGG scales','virtual transitions use explicit maxpool2 and 1x1 channel alignment; each fusion residual uses one Conv3x3-BN-ReLU block'],
          'limitations':['paper-defined fusion topology reimplementation; not exact released VGG layer counts/parameters','virtual branch is necessary fusion state, not a third image backbone','RC requires multiple predictions and conflicts with one shared final prediction; this ID selects V-FuseNet only'],
          'scope':'paper V-FuseNet fusion topology under fixed host/head; not all Beyond RGB variants'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar);virtual=(a+b)/2
        pyramid=[]
        for fusion,sa,sb in zip(self.virtual,encoders.opt.stages,encoders.sar.stages):
            a,b=sa(a),sb(b);virtual=fusion(virtual,a,b);pyramid.append(virtual)
        return pyramid

class MoBaInnovation(nn.Module):
    """Paper CPIA Eq5-11 + exact-source DGFM + training-only MCRM.

    Source CPG/Adapter classes are composed to implement paper prompt injection.
    This deliberately does not copy released DINOv2's direct prompt addition.
    """
    def __init__(self,classes,options):
        super().__init__()
        source=moba_source();self._mask=source.apply_mcrc_mask
        self.mcrm_ratio=float(options.get('mcrm_ratio',1.0))
        if not 0<self.mcrm_ratio<=1:raise ValueError('mcrm_ratio must be in (0,1]')
        pre=(64,64,128,256)
        self.prompts=nn.ModuleList([source.CPIABlock(c,.25) for c in pre])
        self.adapters_opt=nn.ModuleList([source.Adapter(c,mlp_ratio=.0625,prompt_add=True) for c in pre])
        self.adapters_sar=nn.ModuleList([source.Adapter(c,mlp_ratio=.0625,prompt_add=True) for c in pre])
        self.gates=nn.ModuleList([source.BoundaryAwareGatedFusionBlock(c,.25) for c in WIDTHS])
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={
          'method':'MoBaNet-paperCPIA-DGFM-MCRM-stageboundary-R18-adapt',
          'source_identity':source.manifest,'paper':'https://arxiv.org/html/2603.17705v1',
          'retained':['paper CPIA CPG Eq5-8 with modality-specific TFT affine prompts','paper Eq9-11 bottleneck prompt injection via source Adapter(prompt_add=True), before every host stage','exact source difference-guided gate (DGFM) after every host stage','training-only source local modality-conditional masks and hard-pixel modality supervision'],
          'excluded':['frozen shared VFM and its patch/position embeddings','original UPerNet and ordinary AuxHead definitions'],
          'adapters':['BCHW flattened to spatial tokens and restored without changing standard residual blocks','pre-stage widths64/64/128/256 and post-stage gate widths64/128/256/512 replace constant ViT embedding','two training modality pyramids use SAME root FPN64 weights; no additional head parameters'],
          'limitations':['two independent R18 hosts replace shared frozen ViT; original parameter-efficient claim does not transfer','paper prompt-injected composition differs from released DINOv2 directprompt addition; identity explicitly paper-equation variant','MCRM original CLI ratio .25 gives zero masks at B2; explicit adapted ratio '+str(self.mcrm_ratio)+' keeps source floor/split algorithm; 1.0 masks one sample per modality at B2','auxiliary shared-FPN prediction differs from source dedicated C1 AuxHeads; hardpixel goal preserved','dropout in source prompt Adapter retained; up-projection zero initialization initially blocks prompt gradients until first updates'],
          'mcrm':{'ratio':self.mcrm_ratio,'source_cli_ratio':.25,'local_blocks':1,'area':[.1,.3],'aspect':[.5,2.],'auxiliary_weight':.01,'hard_labels':'main prediction incorrect and target !=255','head_policy':'same FPN64 object for all three training predictions'},
          'scope':'paper innovative functions with explicit CNN/common-head bridges; not original frozen-VFM model'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        if self.training:
            if int(len(optical)*self.mcrm_ratio)<2:raise ValueError('MCRM requires >=2 selected samples for both modalities; increase local batch or explicit ratio')
            # Author function mutates tensors; keep caller dataset batch immutable.
            optical,sar=self._mask(optical.clone(),sar.clone(),ratio=self.mcrm_ratio,num_blocks=1,
                block_scale=(.1,.3),aspect_ratio=(.5,2.))
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        pyramid=[];opt_features=[];sar_features=[]
        for prompt,adapter_opt,adapter_sar,gate,sa,sb in zip(self.prompts,self.adapters_opt,self.adapters_sar,self.gates,encoders.opt.stages,encoders.sar.stages):
            h,w=a.shape[-2:];at,bt=_tokens(a),_tokens(b)
            pa,pb=prompt(at,bt,h,w)
            a,b=_map(adapter_opt(at,pa),h,w),_map(adapter_sar(bt,pb),h,w)
            a,b=sa(a),sb(b);h,w=a.shape[-2:]
            z=gate(_tokens(a),_tokens(b),h,w)
            pyramid.append(_map(z,h,w));opt_features.append(a);sar_features.append(b)
        if self.training:self.training_auxiliaries={'opt':opt_features,'sar':sar_features}
        return pyramid




