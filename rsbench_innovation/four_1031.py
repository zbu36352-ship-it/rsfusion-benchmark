"""Pinned public fusion mechanisms transferred to the common host; see FOUR_METHODS_1031.md."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace, MethodType
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.layers import trunc_normal_, DropPath, drop_path
from .stage import guard
from .five_1031 import features

WIDTHS=(64,128,256,512)
VENDOR=Path(__file__).resolve().parents[1]/'third_party_innovation/four_1031'
MANIFEST_SHA='45611d06d926aea0a935538011cf4705490dc55efab5099f19dd0597efb3a636'
VARIANTS={'taffn':'PAPER_TRIPLET32_SAR_SPATIAL_OPTICAL_V2','mrfs':'AUTHOR_IGMA_PCA_IMAGELOSS_V1','miefnet':'DUAL_INPUT_GRAPH6_RELATION_RECURRENT_V1','cfformer':'AUTHOR_RESNET_FCM_S2C_FFM_V1'}

def checked(key):
    raw=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Four-method source manifest changed')
    record=json.loads(raw)[key]
    for rel,sha in record['files'].items():
        if hashlib.sha256((VENDOR/key/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Public source bytes changed: '+key+'/'+rel)
    return record

def declarations(key,rel,names=None,env=None):
    checked(key)
    tree=ast.parse((VENDOR/key/rel).read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and (names is None or n.name in names)]
    if names is not None and {n.name for n in nodes}!=set(names):raise RuntimeError('Missing public declarations')
    ns=dict(torch=torch,nn=nn,F=F,np=np,math=math,trunc_normal_=trunc_normal_,DropPath=DropPath,drop_path=drop_path,Seq=nn.Sequential,Lin=nn.Linear,Conv2d=nn.Conv2d,Module=nn.Module,Parameter=nn.Parameter,Softmax=nn.Softmax)
    if env:ns.update(env)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR/key/rel),'exec'),ns)
    return SimpleNamespace(**ns)

class Base(nn.Module):
    def setup(self,key,options,preserved,adaptations,limits):
        self.image_size=options['image_size'];self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':key,'fusion_variant':VARIANTS[key],'source_identity':checked(key),
            'preserved_innovations':preserved,'added_interfaces':adaptations,'incompatibilities':limits,
            'host_widths':list(WIDTHS),'host_strides':[4,8,16,32],'fusion_pretrained':False,
            'original_whole_model_equivalence':False,'scope':'public mechanism transfer to common host, not original paper system reproduction'}
    def start(self,encoders,a,b):
        guard(encoders,a,b,self.image_size,self.training);self.regularizers={};self.training_auxiliaries={}

class ChunkedPAM(nn.Module):
    """Exact source attention in query chunks; no spatial reduction or sparse/window attention."""
    def __init__(self,source):
        super().__init__();self.source=source
    def forward(self,x):
        m=self.source;B,C,H,W=x.shape
        q=m.query_conv(x).flatten(2).transpose(1,2);k=m.key_conv(x).flatten(2);v=m.value_conv(x).flatten(2)
        def attend(q,k,v):return torch.bmm(v,torch.bmm(q,k).softmax(-1).transpose(1,2))
        chunks=[]
        for part in q.split(256,dim=1):
            chunks.append(checkpoint(attend,part,k,v,use_reentrant=False) if self.training and torch.is_grad_enabled() else attend(part,k,v))
        return m.gamma*torch.cat(chunks,dim=2).reshape(B,C,H,W)+x

class PaperSARSpatialAttention(nn.Module):
    """Equations 1/2/5, sharing SAR spatial weights between both value streams.

    The paper does not specify its dilated-convolution hyperparameters. Kernel3,
    dilation2, padding2 and C-wide Q/K are explicit reconstruction choices.
    """
    def __init__(self,channels=32,query_chunk=256):
        super().__init__()
        self.query_conv=nn.Conv2d(channels,channels,3,padding=2,dilation=2)
        self.key_conv=nn.Conv2d(channels,channels,3,padding=2,dilation=2)
        self.query_chunk=query_chunk

    def forward(self,sar,optical):
        q=self.query_conv(sar).flatten(2).transpose(1,2)
        k=self.key_conv(sar).flatten(2)
        # Paper values are FS and FO themselves, without a value projection.
        with torch.autocast(sar.device.type,enabled=False):
            q,k=q.float(),k.float()
            values=torch.cat((sar.flatten(2).float(),optical.flatten(2).float()),dim=1)
            def attend(query,key,value):
                with torch.autocast(query.device.type,enabled=False):
                    weights=torch.bmm(query,key).softmax(dim=-1)
                    return torch.bmm(value,weights.transpose(1,2))
            chunks=[]
            for query in q.split(self.query_chunk,dim=1):
                chunks.append(checkpoint(attend,query,k,values,use_reentrant=False)
                              if self.training and torch.is_grad_enabled() else attend(query,k,values))
            spatial,cross=torch.cat(chunks,dim=2).chunk(2,dim=1)
        return spatial,cross


class PaperTriplet(nn.Module):
    """Paper three-branch attention plus explicit dense benchmark interfaces."""
    def __init__(self,c,channels=32,query_chunk=256):
        super().__init__()
        self.opt=nn.Conv2d(c,channels,1);self.aux=nn.Conv2d(c,channels,1)
        self.pam=PaperSARSpatialAttention(channels,query_chunk)
        self.alpha=nn.Parameter(torch.zeros(1))
        self.beta=nn.Parameter(torch.zeros(1))
        self.gamma=nn.Parameter(torch.zeros(1))
        self.output=nn.Conv2d(2*channels,c,1)

    def attention_features(self,optical,sar):
        spatial,cross=self.pam(sar,optical)
        with torch.autocast(optical.device.type,enabled=False):
            fo=optical.flatten(2).float()
            # Eq.3 is CxC: normalize over attended channels. The printed sum's
            # upper bound M is inconsistent with that shape; no row-max inversion.
            channel=torch.bmm(fo,fo.transpose(1,2)).softmax(dim=-1)
            eo=self.beta*torch.bmm(channel,fo)
            es=self.alpha*spatial
            ec=self.gamma*cross
        return tuple(x.reshape_as(optical).to(optical.dtype) for x in (es,eo,ec))

    def forward(self,a,b):
        a,b=self.opt(a),self.aux(b)
        es,eo,ec=self.attention_features(a,b)
        # Fig.1: self-branch sum concatenated with the cross branch. Keep the
        # spatial grid for FPN instead of patch GAP/FC; no extra residual/products.
        return self.output(torch.cat((es+eo,ec),dim=1))

class TAFFNInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('taffn',options,
            ['paper E_S=alpha*F_S*A_S^T, E_O=beta*A_O*F_O, E_C=gamma*F_O*A_S^T; SAR spatial weights shared by self/cross branches','three separate zero-initialized learnable scalars; self-sum concatenated with cross branch'],
            ['host widths projected to32 then64->host per scale; replace patch GAP/linear classifier by spatial concatenation and common FPN','four dense scales; exact query-chunk256 with training recomputation; attention products/softmax in FP32'],
            ['paper-guided reconstruction, not unchanged public implementation or original whole model','SAR Q/K kernel3 dilation2 padding2 biasTrue and width32 are explicit choices; paper does not supply full convolution settings','paper channel-attention printed M summation interpreted over C channels for dimensional consistency','full paper training recipe and native patch geometry not reproduced'])
        self.metadata.update(paper_attention_equations=[1,2,3,4,5],
            sar_query_key={'kernel_size':3,'dilation':2,'padding':2,'channels':32,'bias':True},
            attention_precision='fp32_products_softmax',
            retired_variant='PUBLIC_TRIPLET32_DENSE4_V1')
        self.blocks=nn.ModuleList(PaperTriplet(c) for c in WIDTHS)
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);left,right=features(encoders,a,b)
        return [m(x,y) for m,x,y in zip(self.blocks,left,right)]

def fp32_attention_forward(self, *args, **kwargs):
    """Explicit MRFS numerical variant: FP32 attention, original output dtype."""
    reference=next(x for x in args if torch.is_tensor(x) and x.is_floating_point())
    convert=lambda x:x.float() if torch.is_tensor(x) and x.is_floating_point() else x
    with torch.autocast(reference.device.type,enabled=False):
        out=self._original_attention_forward(*(convert(x) for x in args),
            **{key:convert(value) for key,value in kwargs.items()})
    return out.to(reference.dtype)


class MRFSInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('mrfs',options,
            ['IGMAVC mixed spatial/channel complementary gates with corrected dual-stream stage feedback','PCASC ordered self1->cross2from1->self2->cross1from2 chain at all four stages','source eight-feature CNN image fusion branch, intensity/gradient/chroma losses weighted0.5/0.2/1 and outer0.1'],
            ['MiT replaced by R18 widths; PCASC heads1/2/4/8, spatial reduction8/4/2/1','SAR/nDSM replicated three channels for image head only, public host auxiliary input remains1','invert fixed dataset normalization to unit-range images for source gamma/contrast and image loss; common CE replaces source semantic head'],
            ['infrared-specific visual target becomes SAR/nDSM reconstruction target; this cross-domain objective does not recover infrared physics','MFNet released training-loss recipe selected explicitly; full-image fusion branch executes in inference and its full cost is included'])
        s=declarations('mrfs','MFNet/models/modules.py')
        self.correct=nn.ModuleList(s.IGMAVC(c) for c in WIDTHS)
        self.semantic=nn.ModuleList(s.PCASC(c,num_heads=h,sr_ratio=r) for c,h,r in zip(WIDTHS,(1,2,4,8),(8,4,2,1)))
        if options.get('attention_precision')=='fp32':
            for module in self.semantic.modules():
                if isinstance(module,(s.SelfAttention,s.CrossAttention)):
                    module._original_attention_forward=module.forward
                    module.forward=MethodType(fp32_attention_forward,module)
            self.metadata['fusion_variant']=VARIANTS['mrfs']+'_ATTN_FP32'
            self.metadata['attention_precision']='FP32 for all self/cross-attention submodules, including projections; output restored to input dtype; other modules retain common AMP policy'

        image=declarations('mrfs','MFNet/models/Fusion_head.py',{'PointConv','CNNHead'})
        self.image_head=image.CNNHead(in_channels=list(WIDTHS))
        for key in ('opt','sar'):
            for stat in ('mean','std'):self.register_buffer(key+'_'+stat,torch.tensor(options['input_normalization'][key][stat]).view(1,-1,1,1))
        self.register_buffer('sobel_x',torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]]).view(1,1,3,3))
        self.register_buffer('sobel_y',torch.tensor([[1.,2,1],[0,0,0],[-1,-2,-1]]).view(1,1,3,3))
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);raw_a=(a*self.opt_std+self.opt_mean).clamp(0,1);raw_b=(b*self.sar_std+self.sar_mean).clamp(0,1).repeat(1,3,1,1)
        a,b=encoders.opt.stem(a),encoders.sar.stem(b);out=[];vision=[]
        for sa,sb,cor,fuse in zip(encoders.opt.stages,encoders.sar.stages,self.correct,self.semantic):
            a,b=cor(sa(a),sb(b));vision.extend([a,b]);out.append(fuse(a,b))
        self.image=self.image_head(vision,[raw_a,raw_b]);self.raw_inputs=(raw_a,raw_b)
        return out
    @staticmethod
    def chroma(x):
        r,g,b=x[:,0:1],x[:,1:2],x[:,2:3];y=.299*r+.587*g+.114*b
        return (r-y)*.713+.5,(b-y)*.564+.5
    def image_loss(self,target):
        # Source hard-coded CUDA operations made device-local; loss explicitly FP32.
        with torch.autocast(self.image.device.type,enabled=False):
            a,b=(x.float() for x in self.raw_inputs);fused=self.image.float() # source crop-padding Mask=1: benchmark crops contain no artificial padding
            a=a.pow(.5)
            gray=.2989*b[:,0:1]+.587*b[:,1:2]+.114*b[:,2:3]
            b=(1.7*b+(1-1.7)*gray.mean((1,2,3),keepdim=True)).clamp(0,1)
            intensity=F.l1_loss(fused,torch.maximum(a,b))
            def grad(x,k):return F.conv2d(x,k.expand(3,1,3,3),padding=1,groups=3)
            gradient=sum(.5*F.l1_loss(grad(fused,k),torch.maximum(grad(a,k),grad(b,k))) for k in (self.sobel_x,self.sobel_y))
            color=sum(F.l1_loss(x,y) for x,y in zip(self.chroma(fused),self.chroma(a)))
            return .1*(.5*intensity+.2*gradient+color)

def chunked_cross_class(source):
    class ExactChunkedCross(source):
        def forward(self,x1,x2,H,W):
            B,N,C=x1.shape
            q1=self.q1(x1).reshape(B,N,self.num_heads,C//self.num_heads).permute(0,2,1,3)
            q2=self.q2(x2).reshape(B,N,self.num_heads,C//self.num_heads).permute(0,2,1,3)
            if self.sr_ratio>1:
                x1=self.norm1(self.sr1(x1.transpose(1,2).reshape(B,C,H,W)).flatten(2).transpose(1,2))
                x2=self.norm2(self.sr2(x2.transpose(1,2).reshape(B,C,H,W)).flatten(2).transpose(1,2))
            k1,v1=self.kv1(x1).reshape(B,-1,2,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
            k2,v2=self.kv2(x2).reshape(B,-1,2,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
            def attend(q,k,v):return ((q@k.transpose(-2,-1))*self.scale).softmax(-1)@v
            def one(q,k,v):
                values=[]
                for part in q.split(256,dim=2):
                    values.append(checkpoint(attend,part,k,v,use_reentrant=False) if self.training and torch.is_grad_enabled() else attend(part,k,v))
                return torch.cat(values,2).transpose(1,2).reshape(B,N,C)
            return one(q1,k2,v2),one(q2,k1,v1)
    return ExactChunkedCross

class CFFormerInnovation(Base):
    def __init__(self,classes,options,widths=WIDTHS,fp32=False):
        super().__init__();self.setup('cfformer',options,
            ['source FCM spatial-then-channel correction, learned nonnegative normalized two weights, mean/std/max channel descriptors','source FFM two-way Q-otherKV attention with depthwise spatial reduction, local/context split and residual channel embedding','corrected streams feed next host stage; four fused outputs'],
            ['explicit author dual_resnet.py branch, not default dual_segformer.py which currently imports net_utils CMX modules','standard independent R18 stages; heads1/2/4/8, source ResNet reduction1/1/1/2 and SR8/4/2/1','ordinary segmentation decoder replaced by common FPN64; exact query-chunk256 attention and training activation recomputation'],
            ['no native transformer backbone/pretraining equivalence; retain author ResNet fusion path','do not relabel source CMX default branch as the distinct CFFormer mechanism'])
        s=declarations('cfformer','models/new_model/modules.py',{'ChannelWeights','SpatialWeights','FeatureCorrection_s2c','CrossAttention','FeatureInteraction','ChannelEmbed','FeatureFusion'})
        self.correct=nn.ModuleList(s.FeatureCorrection_s2c(c,reduction=r) for c,r in zip(widths,(1,1,1,2)))
        self.fuse=nn.ModuleList(s.FeatureFusion(c,reduction=r,num_heads=h,sr_ratio=sr) for c,r,h,sr in zip(widths,(1,1,1,2),(1,2,4,8),(8,4,2,1)))
        self.fp32 = fp32
        if fp32:
            self.metadata['precision_policy'] = 'All four FCM and FFM inputs, execution and outputs use FP32; encoders and FPN follow the runtime AMP policy'
        for m in self.fuse:
            m.cross.cross_attn.forward=MethodType(chunked_cross_class(s.CrossAttention).forward,m.cross.cross_attn)
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);a,b=encoders.opt.stem(a),encoders.sar.stem(b);out=[]
        for sa,sb,cor,fuse in zip(encoders.opt.stages,encoders.sar.stages,self.correct,self.fuse):
            a,b=sa(a),sb(b)
            if self.fp32:
                with torch.autocast(a.device.type, enabled=False):
                    a,b=cor(a.float(),b.float())
                    out.append(fuse(a,b))
            else:
                a,b=cor(a,b)
                out.append(fuse(a,b))
        return out

def rearrange(x,pattern,**sizes):
    # Four source einops patterns, replaced mechanically to avoid a new dependency.
    if pattern=='b c h w -> b (h w) c':return x.flatten(2).transpose(1,2)
    if pattern=='b (h w) d -> b d h w':return x.transpose(1,2).reshape(x.shape[0],sizes['d'],sizes['h'],sizes['w'])
    if pattern=='b d h w -> b (h w) d':return x.flatten(2).transpose(1,2)
    raise ValueError('Unreviewed source rearrange pattern: '+pattern)

def graph_source():
    env={}
    for f in ('torch_nn.py','torch_edge.py','pos_embed.py','torch_vertex.py'):
        env.update(vars(declarations('miefnet','model/models/gcn_lib/'+f,env=env)))
    return SimpleNamespace(**env)

class MIEFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('miefnet',options,
            ['six source dynamic KNN MaxRelative Grapher+FFN blocks on auxiliary C4, k12..24 dilation1/1/1/1/2/2, stochastic depth0..0.3','512-channel relation affinity32x32 and two zero-initialized gates','source dual-stream transformer cross-values depth1 heads8 and three recurrent DSM-conditioned FFM decoder levels'],
            ['RGB+NIR ResNeXt becomes RGB R18; raw-DSM ViG stem becomes auxiliary R18; retain graph6 core after C4, position grid32 resized toactualC4','four public outputs are three recursive decoder states plus deepest joint transformer state; common FPN replaces final classifier','source unused RelationAwareFusion.context_head/smooth removed; source reversed return assignment and unusual attention residual retained'],
            ['two inputs cannot preserve RGB+NIR+DSM three-modality sensing; NIR is neither fabricated nor copied from SAR','graph encoder relocated to R18 feature refinement, not native raw-height graph encoding; WHU SAR is not elevation','not a full original MIEFNet architecture reproduction'])
        g=graph_source();ff=declarations('miefnet','model/models/ffm.py')
        s=declarations('miefnet','model/models/MIEFNet.py',{'ConvBNReLU','ConvBN','Attention','DropPath','Mlp','Block','get_sinusoid_encoding_table','VisionTransformer','ChannelAtt','RelationAwareFusion'},env={'rearrange':rearrange})
        vs=declarations('miefnet','model/models/vig.py',{'FFN'},env=vars(g))
        self.graph_pos=nn.Parameter(torch.zeros(1,512,32,32))
        self.graph=nn.ModuleList(nn.Sequential(g.Grapher(512,int(k),1 if i<4 else 2,'mr','gelu','batch',True,False,.2,1,drop_path=float(dp)),vs.FFN(512,2048,act='gelu',drop_path=float(dp))) for i,(k,dp) in enumerate(zip(torch.linspace(12,24,6).int().tolist(),torch.linspace(0,.3,6).tolist())))
        self.relation=s.RelationAwareFusion(512,ext=1);del self.relation.context_head;del self.relation.smooth
        self.encoder=s.VisionTransformer(embed_dim=512,depth=1,init_values=0,num_patch_size=64,num_heads=8)
        self.conv=nn.ModuleList(s.ConvBNReLU(a,b,kernel_size=1) for a,b in ((512,256),(256,128),(128,64)))
        self.aux_decode=nn.ModuleList(s.ConvBNReLU(a,b,kernel_size=3) for a,b in ((512,256),(256,128),(128,64)))
        self.fuse=nn.ModuleList(ff.FeatureFusionModule(c,reduction=1,num_heads=8) for c in (256,128,64))
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);left,right=features(encoders,a,b)
        aux=right[-1]+F.interpolate(self.graph_pos,size=right[-1].shape[-2:],mode='bicubic')
        # KNN distance/ranking in FP32 is a disclosed numerical exception.
        with torch.autocast(aux.device.type,enabled=False):
            aux=aux.float()
            for block in self.graph:aux=block(aux)
        vis,aux=self.relation(left[-1],aux);z=self.encoder(vis,aux);out=[None,None,None,z]
        for i,conv,dec,fuse in zip((2,1,0),self.conv,self.aux_decode,self.fuse):
            z=F.interpolate(conv(z),size=left[i].shape[-2:],mode='bicubic',align_corners=False)
            aux=dec(F.interpolate(aux,size=left[i].shape[-2:],mode='bicubic',align_corners=False))
            z=fuse(left[i]+aux,z);out[i]=z
        return out
