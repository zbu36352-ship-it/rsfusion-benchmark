"""Three source-pinned mechanism transfers. Native system equivalence is never claimed."""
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
VENDOR=Path(__file__).resolve().parents[1]/'third_party_innovation/five_1031'
MANIFEST_SHA='95ba8272e43ecde127113dc3d63fd2953677ea04149f7b967ca61a17aeed06f3'

def checked(key):
    raw=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Five-method manifest changed')
    record=json.loads(raw)[key]
    for rel,sha in record['files'].items():
        if hashlib.sha256((VENDOR/key/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Author bytes changed: '+key+'/'+rel)
    return record

def declarations(key,rel,names,env=None,transform=None):
    checked(key)
    tree=ast.parse((VENDOR/key/rel).read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing author declarations')
    tree=ast.Module(body=nodes,type_ignores=[])
    if transform:tree=transform.visit(tree)
    ns=dict(torch=torch,nn=nn,F=F)
    if env:ns.update(env)
    exec(compile(ast.fix_missing_locations(tree),str(VENDOR/key/rel),'exec'),ns)
    return SimpleNamespace(**ns)

def features(encoders,a,b):
    a,b=encoders.opt.stem(a),encoders.sar.stem(b);left=[];right=[]
    for sa,sb in zip(encoders.opt.stages,encoders.sar.stages):
        a,b=sa(a),sb(b);left.append(a);right.append(b)
    return left,right

class Base(nn.Module):
    def setup(self,name,options,retained,adaptations,limits):
        self.image_size=options['image_size'];self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':name,'source_identity':checked(name),'preserved_innovations':retained,
            'added_interfaces':adaptations,'incompatibilities':limits,'host_widths':list(WIDTHS),
            'host_strides':[4,8,16,32],'ordinary_author_heads_instantiated':False,
            'original_whole_model_equivalence':False,'fusion_pretrained':False,
            'scope':'source-pinned mechanism transfer; not published system reproduction'}
    def start(self,encoders,a,b):
        guard(encoders,a,b,self.image_size,self.training)
        self.regularizers={};self.training_auxiliaries={};self.edge_logits=None;self.semantic_auxiliary=None

class MSE(nn.Module):
    """DDHR historical source: concatenate, ratio1 SE, 1x1 reduction, optical residual."""
    def __init__(self,c):
        super().__init__();self.fc1=nn.Linear(2*c,2*c);self.fc2=nn.Linear(2*c,2*c);self.reduce=nn.Conv2d(2*c,c,1)
    def forward(self,a,b):
        x=torch.cat([a,b],1)
        w=torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2,3))))))[:,:,None,None]
        return a+self.reduce(x*w)

class DDHRInnovation(Base):
    def __init__(self,classes,options):
        super().__init__()
        self.setup('ddhrnet',options,['nine MSEs on growing2/3/4 branch banks; concat-SE ratio1-reduce-optical residual','optical deepest state feeds subsequent R18 stages; SAR independent'],
            ['Paddle static graph MSE ported to PyTorch; 2/3/4 banks use retained natural R18 maps','final four optical bank readouts to common FPN'],
            ['original HRNet repeated parallel convolutions and resolution exchange replaced by standard R18; these core host properties cannot be preserved','fusion only at three logical stage boundaries; no native HRNet multiresolution stage equivalence'])
        self.mse=nn.ModuleList(nn.ModuleList(MSE(c) for c in WIDTHS[:n]) for n in (2,3,4))
    def forward_features(self,encoders,optical,sar):
        self.start(encoders,optical,sar)
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar);left=[];right=[]
        for i,(sa,sb) in enumerate(zip(encoders.opt.stages,encoders.sar.stages)):
            a,b=sa(a),sb(b);left.append(a);right.append(b)
            if i>=1:
                left=[m(x,y) for m,x,y in zip(self.mse[i-1],left,right)]
                a=left[-1]
        return left

class CATInnovation(Base):
    def __init__(self,classes,options):
        super().__init__()
        self.setup('catnet',options,['source AFEM shared by two deep modalities, all four CMFM products/sums','both cascaded MSFA/AFF feature decoders; first decoded feature reinjected at all levels in second cascade','source depth-edge RCAB feature, edge prediction and its semantic injection; training edge BCE and first-cascade CE'],
            ['source Swin128/256/512/1024 replaced by R18 host64/128/256/512; CMFM returns doubled widths128/256/512/1024','hardcoded second-cascade12/24/48 spatial grids replaced by actual feature sizes','source edge/saliency output replaced by shared FPN64; two extra deepest features projected to four public widths','binary-mask Canny edge targets replaced by class-index four-neighbour boundaries with void-neighbour exclusion; BCE weight1 retained'],
            ['RGBD binary saliency becomes RGB+SAR or RGB+nDSM dense multiclass segmentation','ordinary binary saliency BCE replaced by common CE, auxiliary first-cascade prediction reuses same FPN','unused source CMFM.ca and per-modality spatial-attention declarations removed; never executed in author forward'])
        self.src=declarations('catnet','models/CatNet.py',{'conv3x3','conv3x3_bn_relu','AFEM','DFEM','RFEM','CMFM','MSFA','CALayer','RCAB','Edge_Module','AFF','ChannelAttention','SpatialAttention'})
        s=self.src;self.afem=s.AFEM(512,512);self.cmfm=nn.ModuleList(s.CMFM(c) for c in WIDTHS)
        for m in self.cmfm:
            del m.ca;del m.dfem.depth_spatial_attention;del m.rfem.rgb_spatial_attention
        self.cascades=nn.ModuleList(nn.ModuleList(s.MSFA(2*WIDTHS[i+1],2*WIDTHS[i]) for i in (2,1,0)) for _ in range(2))
        self.reinject=nn.ModuleList(s.conv3x3_bn_relu(128,c) for c in (1024,512,256))
        self.edge=s.Edge_Module(in_fea=[64,128],mid_fea=32)
        self.edge_feature=s.conv3x3_bn_relu(1,32);self.sal_feature=s.conv3x3_bn_relu(128,32)
        self.project=nn.ModuleList(nn.Conv2d(c,o,1) for c,o in zip((64,256,512,1024),WIDTHS))
        self.training_edge_head=nn.Conv2d(32,1,3,padding=1)
    def cascade(self,idx,p):
        z=p[3];out=[None,None,None,z]
        for layer,i in zip(self.cascades[idx],(2,1,0)):z=layer(z,p[i]);out[i]=z
        return out
    def forward_features(self,encoders,optical,sar):
        self.start(encoders,optical,sar);a,b=features(encoders,optical,sar)
        a[-1],b[-1]=self.afem(a[-1]),self.afem(b[-1])
        p=[m(x,y) for m,x,y in zip(self.cmfm,a,b)];first=self.cascade(0,p)
        second=[first[0]+first[0],None,None,None]
        for layer,i in zip(self.reinject,(3,2,1)):
            # Author second decoder consumes first cascade intermediate skips.
            skip=p[3] if i==3 else first[i]
            second[i]=skip+layer(F.interpolate(first[0],size=skip.shape[-2:],mode='bilinear',align_corners=False))
        result=self.cascade(1,second)
        edge_feature=self.edge_feature(self.edge(b[0],b[1]))
        def output(pyramid):
            merged=F.relu(torch.cat([self.sal_feature(pyramid[0]),edge_feature],1))
            return [self.project[0](merged),*[m(x) for m,x in zip(self.project[1:],pyramid[1:])]]
        if self.training:
            self.semantic_auxiliary=output(first)
            self.edge_logits=self.training_edge_head(F.interpolate(edge_feature,size=optical.shape[-2:],mode='bilinear',align_corners=True))
        return output(result)

class PaddlePort(ast.NodeTransformer):
    """Mechanical framework syntax conversion, no mathematical correction."""
    aliases={'Layer':'Module','Conv2D':'Conv2d','BatchNorm2D':'BatchNorm2d','AdaptiveAvgPool2D':'AdaptiveAvgPool2d','AdaptiveMaxPool2D':'AdaptiveMaxPool2d'}
    def visit_Name(self,n):
        if n.id=='paddle':n.id='torch'
        return n
    def visit_Attribute(self,n):
        self.generic_visit(n)
        if isinstance(n.value,ast.Name) and n.value.id=='nn':n.attr=self.aliases.get(n.attr,n.attr)
        if isinstance(n.value,ast.Name) and n.value.id=='torch' and n.attr=='max':n.attr='amax'
        if isinstance(n.value,ast.Name) and n.value.id=='torch' and n.attr=='concat':n.attr='cat'
        return n
    def visit_Call(self,n):
        self.generic_visit(n)
        for kw in n.keywords:
            if kw.arg=='bias_attr':kw.arg='bias'
            elif kw.arg=='axis':kw.arg='dim'
        if isinstance(n.func,ast.Attribute) and n.func.attr=='transpose' and len(n.args)==1 and isinstance(n.args[0],(ast.List,ast.Tuple)):
            n.func.attr='permute';n.args=n.args[0].elts
        if isinstance(n.func,ast.Attribute) and n.func.attr=='Softmax' and not n.args and not n.keywords:
            n.keywords=[ast.keyword(arg='dim',value=ast.Constant(-1))]
        return n

class DCIFPaperChannelAttention(nn.Module):
    """Paper III-C, equations 10-12; retain the released MLP parameters."""
    def __init__(self, source):
        super().__init__()
        self.dim = source.dim
        self.avg_pooling = source.avg_pooling
        self.max_pooling = source.max_pooling
        self.mlp = source.mlp
        self.mlp[-1] = nn.Sigmoid()

    def forward(self, x1, x2):
        joint = torch.cat((x1, x2), dim=1)
        descriptors = torch.cat((self.avg_pooling(joint), self.max_pooling(joint)), dim=1)
        # Split channels within each sample; reshaping directly to [2,B,C,1,1]
        # would assign another sample's channels when B > 1.
        w1, w2 = self.mlp(descriptors).chunk(2, dim=1)
        return x1 * w1, x2 * w2


class DCIFPaperSpatialAttention(nn.Module):
    """Paper III-C, equations 13-15: independent sigmoid spatial weights."""
    def __init__(self, source):
        super().__init__()
        self.dim = source.dim
        self.mlp = source.mlp
        self.mlp[-1] = nn.Sigmoid()

    def forward(self, x1, x2):
        joint = torch.cat((x1, x2), dim=1)
        descriptors = torch.cat((joint.mean(dim=1, keepdim=True),
                                 joint.amax(dim=1, keepdim=True)), dim=1)
        w1, w2 = self.mlp(descriptors).chunk(2, dim=1)
        return x1 * w1, x2 * w2


class DCIFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__()
        self.setup('dcifnet',options,['four DF-CEM bidirectional signed-difference GAP/GMP gates with own residual and opposite-feature injection','parallel channel/spatial PAIM paths and three EFM gates per stage','corrected dual streams continue to subsequent host stages'],
            ['Paddle classes ported to PyTorch, native FDEM+TSAM branch selected from dual_segformerv2','PAIM follows paper equations10-15: independent sigmoid weights and per-sample channel splits','stage LayerNorm and widths follow common R18; main CE only as released'],
            ['paper-aligned PAIM differs from released singleton/width Softmax and channel reshape; old weights/results are not this variant','unused ChannelEmbed/conv_after_fusion declarations removed; never used in source forward','source MiT and segmentation head omitted; no native-paper geometry equivalence'])
        self.metadata.update(fusion_variant='PAPER_PAIM_SIGMOID_CHANNEL_SPLIT_V1',
                             paper_paim_equations=[10,11,12,13,14,15])
        s=declarations('dcifnet','paddleseg/models/utils/fusion_utils.py',{'GatedFusionMoudle','DifferentialEnhanciveWeight','FeatureDifferentialEnhanciveModule','DualAsymmetricChannelAttentionModule','DualAsymmetricSpatialAttentionModule','ChannelEmbed','TwoStageAttentionModule'},transform=PaddlePort())
        self.correct=nn.ModuleList(s.FeatureDifferentialEnhanciveModule(c,beta=4) for c in WIDTHS)
        self.interact=nn.ModuleList(s.TwoStageAttentionModule(c,beta=1) for c in WIDTHS)
        for m in self.interact:
            m.channel_weights = DCIFPaperChannelAttention(m.channel_weights)
            m.spatial_weights = DCIFPaperSpatialAttention(m.spatial_weights)
            del m.channel_emb;del m.conv_after_fusion;del m.lrelu
        self.norm=nn.ModuleList(nn.ModuleList(nn.LayerNorm(c,eps=1e-6) for _ in range(2)) for c in WIDTHS)
    def forward_features(self,encoders,optical,sar):
        self.start(encoders,optical,sar);a,b=encoders.opt.stem(optical),encoders.sar.stem(sar);out=[]
        for sa,sb,norm,cor,fuse in zip(encoders.opt.stages,encoders.sar.stages,self.norm,self.correct,self.interact):
            a,b=sa(a),sb(b)
            a=norm[0](a.permute(0,2,3,1)).permute(0,3,1,2);b=norm[1](b.permute(0,2,3,1)).permute(0,3,1,2)
            a,b=cor(a,b);out.append(fuse(a,b))
        return out


def boundary_targets(target):
    """Four-neighbour source definition; ignore void and its adjacent pixels."""
    edge=torch.zeros_like(target,dtype=torch.bool);valid=target!=255
    for dim in (1,2):
        one=[slice(None)]*3;two=[slice(None)]*3;one[dim]=slice(1,None);two[dim]=slice(None,-1)
        one,two=tuple(one),tuple(two)
        different=(target[one]!=target[two]) & (target[one]!=255) & (target[two]!=255)
        edge[one]|=different;edge[two]|=different
        # Do not teach an artificial boundary or a false negative next to void.
        # Compute validity from original target, independently of direction.
        void=(target==255)
        valid[one]&=~void[two];valid[two]&=~void[one]
    return edge.long(),valid
