"""Two source-pinned Mamba transfers. Explicit CMSS pretraining is a separate budget cohort."""
import ast,copy,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
from typing import Any,Callable,Optional
from functools import partial
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.checkpoint as torch_checkpoint
from .frequency_1102 import _deps_path
from einops import rearrange,repeat
from timm.layers import DropPath
from .stage import guard
from .sigma import source as sigma_source

WIDTHS=(64,128,256,512)
VARIANTS={'fmtunet':'AUTHOR_SMF4_GMM12_MCAB3_V1','mcfmamba':'AUTHOR_MCMF8DIR_UDEC6_SUPERVISED_V1'}
VENDOR=Path(__file__).resolve().parents[1]/'third_party_innovation/mamba2_1102'
MANIFEST_SHA='1996e6f739f0e542acd2f327a0e774b4179bd54f2a1c87e35897be0a55412068'

def checked(key):
    raw=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Mamba2 source manifest changed')
    data=json.loads(raw);record=data[key]
    for rel,sha in record['files'].items():
        if hashlib.sha256((VENDOR/key/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Mamba author bytes changed: '+key+'/'+rel)
    if hashlib.sha256((VENDOR/'mamba_simple_2.2.2.py').read_bytes()).hexdigest()!=data['dependency']['sha256']:raise RuntimeError('Mamba1 dependency changed')
    return record

def declarations(key,rel,names,env=None):
    checked(key)
    tree=ast.parse((VENDOR/key/rel).read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing author declarations')
    ns=dict(torch=torch,nn=nn,F=F,math=math,np=np,partial=partial,Any=Any,Optional=Optional,Callable=Callable,copy=copy,
        rearrange=rearrange,repeat=repeat,DropPath=DropPath,checkpoint=torch_checkpoint,Linear=nn.Linear,Conv2d=nn.Conv2d,LayerNorm=nn.LayerNorm,Dropout=nn.Dropout,Softmax=nn.Softmax,ACT2FN={'gelu':F.gelu})
    if env:ns.update(env)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR/key/rel),'exec'),ns)
    return SimpleNamespace(**ns)

class ScanBridge:
    """Native grouped FP32 SSM recurrence, CPU custom-autograd reference / installed CUDA core."""
    def __init__(self):self.native=sigma_source().backend
    def scan(self,u,delta,A,B,C,D,delta_bias,delta_softplus=True,**kwargs):
        # The shared CUDA wrapper validates the group dimension before its own unsqueeze.
        # Canonical Mamba1 supplies B,C as [batch,state,length]; add singleton group explicitly.
        if B.ndim==3:B=B.unsqueeze(1)
        if C.ndim==3:C=C.unsqueeze(1)
        with torch.autocast(u.device.type,enabled=False):
            return self.native.scan(u.float().contiguous(),delta.float().contiguous(),A.float().contiguous(),B.float().contiguous(),C.float().contiguous(),D.float().contiguous(),delta_bias.float().contiguous(),delta_softplus,1)
    def __call__(self,u,delta,A,B,C,D=None,z=None,delta_bias=None,delta_softplus=True,return_last_state=False,backend=None):
        if return_last_state:raise ValueError('No incremental inference in fixed image benchmark')
        out=self.scan(u,delta,A,B,C,D,delta_bias,delta_softplus)
        if z is not None:out=out*F.silu(z.float())
        return out.to(u.dtype)

class Base(nn.Module):
    def setup(self,key,options,retained,adaptations,limits):
        self.image_size=options['image_size'];self.regularizers={};self.training_auxiliaries={};self.backend=ScanBridge()
        self.metadata={'method':key,'fusion_variant':VARIANTS[key],'source_identity':checked(key),'retained':retained,'adapters':adaptations,'excluded_or_incompatible':limits,
            'host_widths':list(WIDTHS),'host_strides':[4,8,16,32],'original_whole_model_equivalence':False,'fusion_pretrained':False,
            'scan_precision':'FP32 recurrence; projections follow common AMP','training_recomputation':'mechanism blocks checkpointed; RNG preserved; extra backward work reported'}
    def run(self,module,*args):
        if self.training and torch.is_grad_enabled():return torch_checkpoint.checkpoint(module,*args,use_reentrant=False)
        return module(*args)
    def start(self,encoders,a,b):guard(encoders,a,b,self.image_size,self.training);self.regularizers={};self.training_auxiliaries={}

def mamba1_class(bridge):
    tree=ast.parse((VENDOR/'mamba_simple_2.2.2.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Mamba')
    env=dict(torch=torch,nn=nn,F=F,math=math,rearrange=rearrange,repeat=repeat,causal_conv1d_fn=None,selective_scan_fn=bridge)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(VENDOR/'mamba_simple_2.2.2.py'),'exec'),env)
    return env['Mamba']

class FMTInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('fmtunet',options,
            ['four SE+JointMamba boundaries, four separate Mamba1 directions each, source step2 sampling and extra reverse-direction decimation, merge interpolation and optical-only feedback',
             'twelve GMM blocks in source order 3 self +6 hybrid deformable cross +3 self, native768dim/12heads/3072MLP, shared offset/modulation sampler and separate sigmoid gates',
             'three-scale MCAB source CMUNetSkipConnection/MSAA plus top-down feature skip aggregation'],
            ['native preactivation ResNetV2 replaced by unchanged dual R18; SMF locations remain stem stride2, host stages1/2/3 stride4/8/16, widths64/64/128/256',
             'extra host stage4 provides stride32 bottleneck; project512->768, use source position embedding at adapted8x8 token lattice (original16x16)',
             'MCAB skips shift from strides2/4/8 to4/8/16; native conv_more512 and first three decoder widths256/128/64 produce public four-scale features, deep768->512 projection',
             'ordinary fourth decoder upsample and author class head omitted; common FPN64 provides final prediction'],
            ['not native asymmetric ResNetV2 / ImageNet21K ViT initialization; all fusion scratch under common initialization',
             'source zero-offset grid normalization uses padded sizes and align_corners=False; retained, not silently corrected to another deformable operator',
             'original spatial grids and widths changed; paper whole-model equivalence not claimed'])
        Mamba=mamba1_class(self.backend)
        src=declarations('fmtunet','model/resnet_skip.py',{'SqueezeAndExcitation','SqueezeAndExciteFusionAdd','scan_joint_mamba','merge_joint_mamba','JointMambaFusion'},{'Mamba':Mamba})
        widths=(64,64,128,256);self.se=nn.ModuleList(src.SqueezeAndExciteFusionAdd(c) for c in widths);self.smf=nn.ModuleList(src.JointMambaFusion(c,step_size=2) for c in widths)
        names={'SpatialAttentionModule','ChannelAttentionModule','FusionConv','MSAA','CMUNetSkipConnection','Attention','Mlp','DeformableCrossAttentionModule','HybridAttention','HybridDeformableAttentionBlock','Block','Encoder','Conv2dReLU','DecoderBlock'}
        source=declarations('fmtunet','model/modeling.py',names)
        cfg=SimpleNamespace(hidden_size=768,transformer={'num_heads':12,'mlp_dim':3072,'attention_dropout_rate':0.,'dropout_rate':.1})
        self.embed=nn.ModuleList(nn.Conv2d(512,768,1) for _ in range(2));self.position=nn.Parameter(torch.zeros(1,(self.image_size//32)**2,768));self.embed_dropout=nn.Dropout(.1)
        self.gmm=source.Encoder(cfg,False)
        self.mcab=source.CMUNetSkipConnection([256,128,64],[256,128,64])
        self.conv_more=source.Conv2dReLU(768,512,kernel_size=3,padding=1,use_batchnorm=True)
        self.decoder=nn.ModuleList(source.DecoderBlock(i,o,s) for i,o,s in zip((512,256,128),(256,128,64),(256,128,64)))
        self.deep_project=nn.Conv2d(768,512,1)
    def smf_boundary(self,index,a,b):
        se=self.se[index]
        if index in (0,3):x,y=se(a,b),se(b,a)
        else:x,y=se.se_rgb(a),se.se_depth(b)
        return self.run(self.smf[index],x,y)
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b)
        # Split existing standard stem before its existing maxpool; no host replacement.
        for i in range(3):a,b=encoders.opt.stem[i](a),encoders.sar.stem[i](b)
        a=self.smf_boundary(0,a,b);a,b=encoders.opt.stem[3](a),encoders.sar.stem[3](b);skips=[]
        for i,(sa,sb) in enumerate(zip(encoders.opt.stages,encoders.sar.stages)):
            a,b=sa(a),sb(b)
            if i<3:a=self.smf_boundary(i+1,a,b);skips.append(a)
        x,y=[self.embed_dropout(p(z).flatten(2).transpose(1,2)+self.position) for p,z in zip(self.embed,(a,b))]
        for block in self.gmm.layer:x,y,_=self.run(block,x,y)
        x=self.gmm.encoder_norm(x);y=self.gmm.encoder_normd(y)
        z=(x+y).transpose(1,2).reshape(len(a),768,a.shape[-2],a.shape[-1]);out=[None,None,None,self.deep_project(z)]
        processed=self.mcab(skips[::-1]);z=self.conv_more(z)
        # Keep decoder BatchNorm outside checkpointing: recomputation would update running statistics twice.
        for level,block,skip in zip((2,1,0),self.decoder,processed):z=block(z,skip);out[level]=z
        return out


def mcf_source(bridge):
    src=declarations('mcfmamba','models/_vmamba/vmamba.py',{'mamba_init','SS2Dv0','Mlp'},{'selective_scan_fn':bridge})
    class SS2D(src.SS2Dv0,nn.Module):
        def __init__(self,d_model,d_state=16,**kwargs):self.__initv0__(d_model=d_model,d_state=d_state,**kwargs)
    block=declarations('mcfmamba','models/_vmamba/vmamba.py',{'VSSBlock'},{'SS2D':SS2D,'Mlp':src.Mlp})
    dec=declarations('mcfmamba','models/utils/_mcfmamba/UDecoderVM.py',{'PatchExpand','FinalPatchExpand_X4','DecoderLayer','UDecoderVM'},{'VSSBlock':block.VSSBlock})
    fuse=declarations('mcfmamba','models/utils/_mcfmamba/fuionmamba.py',{'MC_SS2D','FusionMCMF'},{'mamba_init':src.mamba_init,'selective_scan_fn':bridge})
    return SimpleNamespace(**(vars(src)|vars(dec)|vars(fuse)))

class MCFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('mcfmamba',options,
            ['four MC_SS2D: eight ordered modality/row/column/forward/backward scan groups; source initialization, per-group projections, modality gates and own residuals',
             'U-shaped three PatchExpand stages and all six VSS blocks, source ordering blocks before concatenating corresponding fused skip'],
            ['dual VMamba encoder replaced by standard independent R18; width96/192/384/768 ->64/128/256/512; state16,expansion2,depth2/2/2 retained',
             'three decoder states and deepest fused state enter common FPN64; ordinary FinalPatchExpand_X4/class head removed for segmentation',
             'common CE replaces ordinary CE+Dice; CMSS mask/reconstruction path provided separately, not silently mixed into100epoch supervised loss'],
            ['no VMamba encoder blocks or native VMamba pretraining retained',
             'CMSS published MSS config names unregistered EncFusDec; compatible reconstruction variant explicitly reuses released MCFMamba encoder/fusion/decoder',
             'CMSS is a separate pretraining stage, so CMSS variants have additional budget and cannot be labelled same-budget supervised runs'])
        self.src=mcf_source(self.backend);self.fusion=self.src.FusionMCMF(list(WIDTHS))
        self.decoder=self.src.UDecoderVM(num_classes=classes,in_channels=list(WIDTHS[::-1]),depths=[2,2,2,2],ssm_d_state=16)
        del self.decoder.upsample;del self.decoder.output
        self.last_decoder_feature=None
    def forward_features(self,encoders,a,b,masks=None):
        self.start(encoders,a,b);a,b=encoders.opt.stem(a),encoders.sar.stem(b)
        if masks is not None:
            if len(masks)!=2 or masks[0].shape!=(len(a),1,*a.shape[-2:]) or masks[1].shape!=masks[0].shape:raise ValueError('CMSS requires complementary stride4 masks')
            a,b=a*(1-masks[0]),b*(1-masks[1])
        left=[];right=[]
        for sa,sb in zip(encoders.opt.stages,encoders.sar.stages):a,b=sa(a),sb(b);left.append(a);right.append(b)
        p=[self.run(layer,x,y) for layer,x,y in zip(self.fusion.fusion_layers,left,right)]
        z=p[-1];out=[None,None,None,z]
        for level,layer in zip((2,1,0),self.decoder.layers_up):z=self.run(layer,z,p[level]);out[level]=z
        self.last_decoder_feature=z if self.training else None
        return out

class CMSSPretrainer(nn.Module):
    """Separate train-only reconstruction phase; never reads validation/test or uses segmentation labels."""
    def __init__(self,model):
        super().__init__();self.encoders=model.encoders;self.fusion=model.fusion
        self.expand=self.fusion.src.FinalPatchExpand_X4(dim=64);self.predict=nn.Conv2d(64,4,1,bias=False)
        self.mask_source=declarations('mcfmamba','dataers/get_mask.py',{'MaskGenerator'}).MaskGenerator
    def forward(self,a,b,masks=None):
        if masks is None:
            generator=self.mask_source(input_size=list(a.shape[-2:]),mask_ratio=.5,strategy='comp')
            pairs=[generator() for _ in range(len(a))]
            masks=tuple(torch.as_tensor(np.stack([p[i] for p in pairs]),device=a.device,dtype=a.dtype) for i in (0,1))
        self.fusion.forward_features(self.encoders,a,b,masks=masks)
        prediction=self.predict(self.expand(self.fusion.last_decoder_feature))
        masks_full=[x.repeat_interleave(4,2).repeat_interleave(4,3) for x in masks]
        # Author Lmse averages over full B,C,H,W including zeroed visible locations.
        with torch.autocast(a.device.type,enabled=False):loss=F.mse_loss(prediction[:,:3].float()*masks_full[0],a.float()*masks_full[0])+F.mse_loss(prediction[:,3:].float()*masks_full[1],b.float()*masks_full[1])
        return prediction,loss,masks
