"""Declared Swin-host adaptations of SHA-pinned author block mechanisms.

No foundation checkpoint, native decoder, artificial pyramid or original freeze
policy is inherited. The core owns common host weights, head and training mask.
"""
import ast
import math
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.specialized import source_integrity, load_exact_component, SOURCES


def _classes(method, relative, names):
    check = source_integrity(method)
    if check['failures']:
        raise RuntimeError('Pinned author source changed: '+str(check['failures']))
    path = SOURCES / method / relative
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise RuntimeError('Author class not found')
    namespace = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return [namespace[n] for n in names]


def _tokens(x):
    return x.flatten(2).transpose(1,2)


def _map(x, ref):
    return x.transpose(1,2).reshape_as(ref)


class MixedLowRank(nn.Module):
    """Author Linear mixed branch: no alpha/r scaling in multimodal MLP."""
    def __init__(self, cin, cout, rank):
        super().__init__()
        if rank < 1:
            raise ValueError('rank must be positive')
        self.lora_Ax=nn.Parameter(torch.empty(rank,cin))
        self.lora_Ay=nn.Parameter(torch.empty(rank,cin))
        self.lora_Bx=nn.Parameter(torch.zeros(cout,rank))
        self.lora_By=nn.Parameter(torch.zeros(cout,rank))
        self.lora_wx=nn.Parameter(torch.full((1,),.5))
        self.lora_wy=nn.Parameter(torch.full((1,),.5))
        nn.init.kaiming_uniform_(self.lora_Ax,a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_Ay,a=math.sqrt(5))
    def forward(self,x,y):
        dx=F.linear(F.linear(x,self.lora_Ax),self.lora_Bx)
        dy=F.linear(F.linear(y,self.lora_Ay),self.lora_By)
        return self.lora_wx*dx+(1-self.lora_wx)*dy, self.lora_wy*dy+(1-self.lora_wy)*dx


class QVLowRank(nn.Module):
    """Author MergedLinear q/v only: independent streams and alpha/r scaling."""
    def __init__(self, channels, rank=4, alpha=1.):
        super().__init__()
        if rank < 1:
            raise ValueError('rank must be positive')
        self.rank=rank; self.scaling=alpha/rank
        self.A=nn.Parameter(torch.empty(2,rank,channels))
        self.B=nn.Parameter(torch.zeros(2,channels,rank))
        # Upstream combined matrix Kaiming initialization; same fan_in here.
        nn.init.kaiming_uniform_(self.A.view(2*rank,channels),a=math.sqrt(5))
    def forward(self,x):
        q=F.linear(F.linear(x,self.A[0]),self.B[0])*self.scaling
        v=F.linear(F.linear(x,self.A[1]),self.B[1])*self.scaling
        return torch.cat([q,torch.zeros_like(q),v],dim=-1)


ALIASES={'m2_hm3e_glm':'m2_hm3e_glm','m2_dino':'m2_hm3e_glm',
         'm2-hm3e+glm':'m2_hm3e_glm','moba_cpia_dgfm':'moba_cpia_dgfm',
         'mobanet':'moba_cpia_dgfm','mf_mmadapter':'mf_mmadapter',
         'mf_mmlora':'mf_mmlora','mf-mmadapter':'mf_mmadapter',
         'mf-mmlora':'mf_mmlora'}


class BlockSchedule(nn.Module):
    def __init__(self,method,widths,cfg=None,backbone='swin_t'):
        super().__init__()
        cfg=dict(cfg or {}); self.method=ALIASES.get(method.lower(),method)
        if backbone not in {'swin_t','swint','swin_tiny'}:
            raise ValueError('Block mechanisms require Swin attention/MLP positions; no ResNet surrogate')
        if len(widths)!=4 or min(widths)<16:
            raise ValueError('Four valid host stage widths required')
        self.widths=tuple(widths); self.regularizers={}; self.tasc_forward=False
        self.manifest={'identity':'shared_host_mechanism_adaptation',
          'method':self.method,'source':None,'removed':['foundation backbone/checkpoint','native decoder','native freeze policy'],
          'host_widths':list(widths),'task':'dense_segmentation','training_mechanisms':[]}
        if self.method=='m2_hm3e_glm':
            self.manifest['source']=source_integrity('m2dino')
            HM3E=load_exact_component('m2dino','HM3EAdapter')
            GLM=load_exact_component('m2dino','GatedLateralModule')
            self.indices=(2,5,8,9,10,11)
            stages=(1,2,2,2,3,3)
            self.hm3e=nn.ModuleDict({str(i):HM3E(widths[s],rank=int(cfg.get('rank',32))) for i,s in zip(self.indices,stages)})
            self.deep_fuse=nn.Conv2d(2*widths[3],widths[3],1)
            self.up_proj=nn.ModuleList([nn.Conv2d(widths[s+1],widths[s],1) for s in range(3)])
            self.glm=nn.ModuleList([GLM(widths[s],widths[s]) for s in range(3)])
            self.tasc_forward=bool(cfg.get('tasc_forward',False))
            if self.tasc_forward:
                self.shallow=nn.Sequential(nn.Conv2d(1,32,7,stride=4,padding=3),nn.ReLU(inplace=True))
                self.shallow_inject=nn.Conv2d(32,widths[0],1)
                self.shallow_gate=nn.Sequential(nn.Conv2d(widths[0],1,1),nn.Sigmoid())
            self._shallow=None
            self.manifest.update(insert_global_indices=list(self.indices),
              changes=['auxiliary tokens from current SAR host state instead of separate projector',
                       'six adapter positions remapped from 24 flat ViT blocks to 12 Swin blocks',
                       'four native host scales; topdown GLM channel transitions explicitly projected',
                       'deep auxiliary expert replaced by host SAR deepest state',
                       'GLM extended to three transitions to expose four host-width outputs'],
              tasc_forward=self.tasc_forward,tasc_sobel_loss=False,dense_experts=3)
        elif self.method=='moba_cpia_dgfm':
            variant=cfg.get('code_variant')
            if variant!='released_dinov2_direct_prompt':
                raise ValueError('MoBa requires explicit code_variant=released_dinov2_direct_prompt; paper Eq9 is not silently mixed')
            self.manifest['source']=source_integrity('mobanet')
            CPIA=load_exact_component('mobanet','CPIABlock')
            DGFM=load_exact_component('mobanet','BoundaryAwareGatedFusionBlock')
            self.cpia=nn.ModuleList([CPIA(c,float(cfg.get('ratio',.25))) for c in widths])
            self.dgfm=nn.ModuleList([DGFM(c) for c in widths])
            if cfg.get('mcrm',False):
                raise ValueError('MCRM needs separately audited masking + auxiliary heads + hard-pixel loss; structural schedule does not implement it')
            self.manifest.update(code_variant=variant,changes=['stage-before direct prompt residual','stage-after DGFM','DINO shared encoder replaced by independent common host streams'],mcrm=False)
        elif self.method in {'mf_mmadapter','mf_mmlora'}:
            self.manifest['source']=source_integrity('mfnet')
            SE=_classes('mfnet','UNetFormer_MMSAM.py',['SqueezeAndExcitation','SEFusion'])[1]
            self.se=nn.ModuleList([SE(c) for c in widths])
            self.block_stages=(0,0,1,1,2,2,2,2,2,2,3,3)
            if self.method=='mf_mmadapter':
                Adapter=_classes('mfnet','MedSAM/models/common/adapter.py',['Adapter'])[0]
                self.att_a=nn.ModuleList([Adapter(widths[s]) for s in self.block_stages])
                self.att_b=nn.ModuleList([Adapter(widths[s]) for s in self.block_stages])
                self.mlp_a=nn.ModuleList([Adapter(widths[s],skip_connect=False) for s in self.block_stages])
                self.mlp_b=nn.ModuleList([Adapter(widths[s],skip_connect=False) for s in self.block_stages])
                self.wx=nn.Parameter(torch.full((12,),.5)); self.wy=nn.Parameter(torch.full((12,),.5))
            else:
                rank=int(cfg.get('rank',4)); alpha=float(cfg.get('alpha',1.))
                self.qv_a=nn.ModuleList([QVLowRank(widths[s],rank,alpha) for s in self.block_stages])
                self.qv_b=nn.ModuleList([QVLowRank(widths[s],rank,alpha) for s in self.block_stages])
                self.lin1=nn.ModuleList([MixedLowRank(widths[s],4*widths[s],rank) for s in self.block_stages])
                self.lin2=nn.ModuleList([MixedLowRank(4*widths[s],widths[s],rank) for s in self.block_stages])
            self.manifest.update(changes=['inside each host attention/MLP block','native DFM artificial pyramid removed; SE/add retained at real four host stages','independent host weights replace shared SAM encoder'], qkv_lora_targets=['q','v'] if self.method=='mf_mmlora' else [],mlp_scaling='none_author_multimodal',qv_scaling='alpha/r',training_mechanisms=[])
        else:
            raise KeyError(method)
        if self.manifest['source']['failures']:
            raise RuntimeError('Author source SHA mismatch')
    def reset(self):
        self.regularizers={}
        if hasattr(self,'_shallow'): self._shallow=None
    def set_inputs(self,opt,sar):
        if self.tasc_forward:
            self._shallow=self.shallow(sar)
    def before_stage(self,stage,a,b):
        if self.method=='moba_cpia_dgfm':
            H,W=a.shape[-2:]; p,q=self.cpia[stage](_tokens(a),_tokens(b),H,W)
            return a+_map(p,a), b+_map(q,b)
        return a,b
    def attention_output(self,stage,local,global_index,a,b):
        # Receives attention branch BEFORE addition to shortcut and stochastic depth.
        if self.method=='mf_mmadapter':
            aa=self.att_a[global_index](a.permute(0,2,3,1)).permute(0,3,1,2)
            bb=self.att_b[global_index](b.permute(0,2,3,1)).permute(0,3,1,2)
            return aa,bb
        return a,b
    def qkv_delta(self,stage,local,global_index,a,b):
        # Inputs/outputs BHWC; only q/v get dynamic deltas, K stays zero.
        if self.method=='mf_mmlora':
            return self.qv_a[global_index](a),self.qv_b[global_index](b)
        return None
    def mlp_pair(self,stage,local,global_index,a,b,mlp_a,mlp_b):
        # Torchvision MLP: Linear,GELU,Dropout,Linear,Dropout. BHWC inputs.
        if self.method=='mf_mmlora':
            da,db=self.lin1[global_index](a,b)
            aa=mlp_a[0](a)+da; bb=mlp_b[0](b)+db
            aa=mlp_a[2](mlp_a[1](aa)); bb=mlp_b[2](mlp_b[1](bb))
            da,db=self.lin2[global_index](aa,bb)
            return mlp_a[4](mlp_a[3](aa)+da),mlp_b[4](mlp_b[3](bb)+db)
        aa,bb=mlp_a(a),mlp_b(b)
        if self.method=='mf_mmadapter':
            da=self.mlp_a[global_index](a); db=self.mlp_b[global_index](b)
            return aa+self.wx[global_index]*da+(1-self.wx[global_index])*db,bb+self.wy[global_index]*db+(1-self.wy[global_index])*da
        return aa,bb
    def after_attention(self,stage,local,global_index,a,b):
        return a,b
    def after_mlp(self,stage,local,global_index,a,b):
        if self.method=='m2_hm3e_glm' and str(global_index) in self.hm3e:
            H,W=a.shape[-2:]
            a=_map(self.hm3e[str(global_index)](_tokens(a),H,W,x_aux_token=_tokens(b)),a)
        return a,b
    def after_stage(self,stage,a,b):
        if self.method=='moba_cpia_dgfm':
            H,W=a.shape[-2:]
            z=_map(self.dgfm[stage](_tokens(a),_tokens(b),H,W),a)
        elif self.method in {'mf_mmadapter','mf_mmlora'}:
            z=self.se[stage](a,b)
        else:
            z=None
        return a,b,z
    def readout(self,opt_features,sar_features,z_features):
        if self.method!='m2_hm3e_glm':
            return z_features
        z=[None]*4
        z[3]=self.deep_fuse(torch.cat([opt_features[3],sar_features[3]],1))
        for s in (2,1,0):
            up=F.interpolate(self.up_proj[s](z[s+1]),size=opt_features[s].shape[-2:],mode='bilinear',align_corners=False)
            z[s]=self.glm[s](opt_features[s],up)
        if self.tasc_forward:
            if self._shallow is None:
                raise RuntimeError('TASC forward requires core set_inputs(opt,sar) before forward')
            inj=self.shallow_inject(self._shallow)
            if inj.shape[-2:]!=z[0].shape[-2:]:
                inj=F.interpolate(inj,size=z[0].shape[-2:],mode='bilinear',align_corners=False)
            z[0]=z[0]+inj*self.shallow_gate(inj)
        return z


def build_block(method,widths,cfg=None,backbone='swin_t'):
    canonical=ALIASES.get(method.lower())
    return BlockSchedule(canonical,widths,cfg,backbone) if canonical else None
