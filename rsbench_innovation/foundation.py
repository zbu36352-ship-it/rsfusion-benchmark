"""Source-pinned MFNet-MMAdapter and M2-DINO fusion transfers to the fixed hosts.

These are explicitly CNN mechanism transfers, not frozen-SAM/DINO PEFT models.
Named author declarations remain pinned; paper corrections are explicit local modules.
No author training entry is imported.
"""
import ast
import functools
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .m2dino_paper import PaperSpatialExpert,PaperGatedLateralModule,PAPER_REVISION

ROOT=Path(__file__).resolve().parents[1]
WIDTHS=(64,128,256,512)
PINS={
 'mfnet':{'repo':'sstary/SSRS','commit':'6aabefdd4123842afc822463e0b8be3965e39b6c',
   'files':{
     'MedSAM/models/common/adapter.py':'7c86113565c5b62499c8c4393ec70a9a2ab8cbc3cb64d4fbbcd01c9ab088f2f8',
     'UNetFormer_MMSAM.py':'7759a221cfc1ad9ba2582aa7999cc16132c207a034dc7278b7701b6f99346062',
     'MedSAM/models/ImageEncoder/vit/adapter_fusionblock.py':'ae1e03e0103eb89b4abd4a3d9e4c9c5d39803e7a4b0037e85bd2e366c1ca8605'}},
 'm2dino':{'repo':'hebi2000/M2-DINO','commit':'8ee624e1cfac4ce4fdb8f592a3fb40b1bb60f0bc',
   'files':{
     'src/m2dino/models/fusion/blocks.py':'7f64244275b905855ec9cfdf88eb1034aa7ea05d8d05f89c24a9be1e6593388b',
     'src/m2dino/models/adapters/hm3e.py':'471a4878942432ca5fa81699b2e3e7b5d9b67fb8012773e16626da5b23ab69a3',
     'src/m2dino/models/fusion/glm.py':'9a22422a9281e06e8efc0ea1a318c637fecaf5046305cb2e8786ad6e6f496274',
     'src/m2dino/models/components/auxiliary.py':'8f5a9df9a679492732b26775675471f47caae3677a4ad906dfdc7e32ec29b6aa',
     'src/m2dino/models/m2dino.py':'9791e3aaf9b84aad7d6894a3822de77188aa7c80bb9d41eadb3bce3fe74d3031'}},
}


def author_text(key,relative):
    record=PINS[key]
    manifest=json.loads((ROOT/'third_party_m/specialized/source_manifest.json').read_text())[key]
    if manifest['repo']!=record['repo'] or manifest['commit']!=record['commit']:
        raise RuntimeError('Unrecognized foundation-method source revision: '+key)
    raw=(ROOT/'third_party_m/specialized'/key/relative).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=record['files'][relative]:
        raise RuntimeError('Author source SHA mismatch: '+key+'/'+relative)
    return raw.decode('utf-8-sig')


def declarations(key,relative,names,env):
    text=author_text(key,relative)
    nodes=[n for n in ast.parse(text).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing source declarations')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/'third_party_m/specialized'/key/relative),'exec'),env)
    return env


@functools.lru_cache(None)
def mf_source():
    env={'torch':torch,'nn':nn,'F':F}
    declarations('mfnet','MedSAM/models/common/adapter.py',{'Adapter'},env)
    declarations('mfnet','UNetFormer_MMSAM.py',{'Norm2d','SqueezeAndExcitation','SEFusion'},env)
    # Pin the full source forward used as the bridge's algebraic reference.
    author_text('mfnet','MedSAM/models/ImageEncoder/vit/adapter_fusionblock.py')
    return SimpleNamespace(**env,manifest=PINS['mfnet'])


class MMAdapterBridge(nn.Module):
    """Released modality adapters and unconstrained lambda-weighted exchange.

    Relocated after an unmodified CNN BasicBlock. Host blocks supply the common
    feature transform; SAM attention/MLP projections are not instantiated here.
    """
    def __init__(self,channels):
        super().__init__();src=mf_source()
        self.Img_Adapter=src.Adapter(channels)
        self.DSM_Adapter=src.Adapter(channels)
        self.MLPx_Adapter=src.Adapter(channels,skip_connect=False)
        self.MLPy_Adapter=src.Adapter(channels,skip_connect=False)
        self.norm2=nn.LayerNorm(channels)
        self.wx_Adapter=nn.Parameter(torch.full((1,),.5))
        self.wy_Adapter=nn.Parameter(torch.full((1,),.5))
    def forward(self,optical,sar):
        x=self.Img_Adapter(optical.permute(0,2,3,1))
        y=self.DSM_Adapter(sar.permute(0,2,3,1))
        ax=self.MLPx_Adapter(self.norm2(x))
        ay=self.MLPy_Adapter(self.norm2(y))
        left=x+self.wx_Adapter*ax+(1-self.wx_Adapter)*ay
        right=y+self.wy_Adapter*ay+(1-self.wy_Adapter)*ax
        return left.permute(0,3,1,2).contiguous(),right.permute(0,3,1,2).contiguous()


class MFInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();src=mf_source()
        self.interactions=nn.ModuleList(nn.ModuleList(MMAdapterBridge(c) for _ in range(2)) for c in WIDTHS)
        self.deep_opt=nn.Conv2d(512,256,1)
        self.deep_sar=nn.Conv2d(512,256,1)
        def pyramid(optical):
            return nn.ModuleList([
                nn.Sequential(nn.ConvTranspose2d(256,256,2,2),src.Norm2d(256) if optical else nn.BatchNorm2d(256),
                              nn.GELU(),nn.ConvTranspose2d(256,256,2,2)),
                nn.Sequential(nn.ConvTranspose2d(256,256,2,2)),
                nn.Identity(),nn.MaxPool2d(2,2)])
        self.pyramid_opt=pyramid(True);self.pyramid_sar=pyramid(False)
        self.dfm=nn.ModuleList(src.SEFusion(256) for _ in WIDTHS)
        self.output_project=nn.ModuleList(nn.Conv2d(256,c,1) for c in WIDTHS)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={
          'method':'MFNet-MMAdapter-DFM-blockboundary-dualR18-FPN64-adapt',
          'paper':'https://doi.org/10.1109/TGRS.2025.3585238','source_identity':src.manifest,
          'variant':'MMAdapter; MMLoRA is an alternative paper variant and is not stacked into this ID',
          'retained':['source four per-block modality adapters, including within-modality residual adaptation and cross-modality bottleneck features',
                      'two trainable scalar lambda mixtures initialized0.5; simultaneous bidirectional feedback to subsequent blocks',
                      'complete source two-branch DFM resampling: learned transpose-conv x4/x2, identity and maxpool/2; RGB LayerNorm2d vs SAR BatchNorm retained',
                      'four source256D independent-per-modality squeeze/excitation weighted sums (DFM fusion)'],
          'adapters':['eight unmodified standard BasicBlocks per stream provide the host transform; adapters run after each paired BasicBlock',
                      'host widths64/128/256/512 replace constant SAM1024; bottleneck ratio0.25 retained',
                      'deepest512D stride32 host features project to256 and bilinearly lift to stride16, providing the single-scale input required by original DFM',
                      'original learned DFM pyramid and256D SE modules retained; final1x1 projections restore64/128/256/512 public interfaces',
                      'released Adapter GELU retained; paper displayed equations use ReLU',
                      'source UNetFormer decoder replaced with exact common FPN64'],
          'excluded':['SAM patch/position embeddings, SAM attention/MLP layers and SAM pretrained weights',
                      'alternative MMLoRA implementation; no claim of simultaneously reproducing both variants'],
          'limitations':['two independent, fully trainable R18 replace one shared frozen SAM; no native PEFT/parameter-sharing claim',
                         'block-boundary adapters preserve exchange algebra but not SAM sublayer injection positions',
                         'DFM receives projected/upsampled CNN features instead of a SAM stride16 embedding; not a full MFNet reproduction'],
          'scope':'MMAdapter and DFM fusion-mechanism transfer with explicit host/topology changes'}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        for left,right,adapters in zip(encoders.opt.stages,encoders.sar.stages,self.interactions):
            for la,lb,adapter in zip(left,right,adapters):
                a,b=la(a),lb(b)
                a,b=adapter(a,b)
        a=F.interpolate(self.deep_opt(a),scale_factor=2,mode='bilinear',align_corners=False)
        b=F.interpolate(self.deep_sar(b),scale_factor=2,mode='bilinear',align_corners=False)
        return [out(fuse(pa(a),pb(b))) for pa,pb,fuse,out in zip(self.pyramid_opt,self.pyramid_sar,self.dfm,self.output_project)]


@functools.lru_cache(None)
def m2_source():
    env={'torch':torch,'nn':nn,'F':F}
    declarations('m2dino','src/m2dino/models/fusion/blocks.py',{
       'DepthwiseSeparableConv','ChannelAttention','EfficientSpatialAttention','DenseMultiScaleBlock','CSDFModule'},env)
    declarations('m2dino','src/m2dino/models/adapters/hm3e.py',{'AuxProjector','OpticalConditionedRouter','HM3EAdapter'},env)
    declarations('m2dino','src/m2dino/models/fusion/glm.py',{'GatedLateralModule'},env)
    declarations('m2dino','src/m2dino/models/components/auxiliary.py',{'AuxiliaryExpert'},env)
    author_text('m2dino','src/m2dino/models/m2dino.py')
    return SimpleNamespace(**env,manifest=PINS['m2dino'])


class M2DINOInnovation(nn.Module):
    def __init__(self,classes,options):
        super().__init__();src=m2_source()
        self.hm3e=nn.ModuleList(src.HM3EAdapter(c,rank=32) for c in (64,128,256,512,512,512))
        for c,adapter in zip((64,128,256,512,512,512),self.hm3e):
            adapter.expert_spatial=PaperSpatialExpert(c,32)
        self.aux_project=nn.ModuleList(src.AuxProjector(c,patch_size=1,embed_dim=c) for c in WIDTHS)
        self.auxiliary=src.AuxiliaryExpert(in_chans=1)
        # Released out_gate is computed then ignored by the full model. Keep its
        # inference arithmetic, freeze only these unreachable-from-loss parameters.
        self.auxiliary.out_gate.requires_grad_(False)
        self.deep_aux_project=nn.Conv2d(1024,512,1)
        self.fusion_23=nn.Conv2d(1024,512,1)
        self.proj_23=nn.Conv2d(512,256,1)
        self.gated_lat_17=PaperGatedLateralModule(256,256)
        self.gated_lat_11=PaperGatedLateralModule(128,256)
        self.proj_5=nn.Conv2d(64,256,1)
        self.shallow_inject=nn.Conv2d(32,256,1)
        self.shallow_gate=nn.Sequential(nn.Conv2d(256,1,1),nn.Sigmoid())
        self.output_project=nn.ModuleList(nn.Conv2d(256,c,1) for c in WIDTHS)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={
          'method':'M2-DINO-paper-spatial135-normalizedGLM-dualR18-FPN64-adapt',
          'implementation_revision':PAPER_REVISION,
          'paper_corrections':{'spatial':'III-B2 p5: parallel depthwise dilation1/3/5 plus internal dense router',
                               'GLM':'III-C p6 Eq4-6: GN+ReLU both inputs and Conv3x3-GN-ReLU-Conv1x1-Sigmoid gates'},
          'paper_unspecified_choices':{'internal_router':'tokenwise rank->rank/4->3 ReLU MLP with dense softmax; conditioned on projected spatial input','GN_groups':8,'GLM_gate_hidden_width':256,'bias':'PyTorch Conv/Linear defaults except spatial projections/convolutions bias=False'},
          'paper':'https://doi.org/10.1109/JSTARS.2026.3738918','source_identity':src.manifest,
          'retained':['six source H-M3E forward paths with paper-corrected spatial135 experts; dense optical-conditioned three-expert routing, rank32 and zero-initialized expert outputs',
                      'complete source CSDF: channel attention, factorized spatial attention, dense dilated6/12/18 branch, learned softmax branch weights and residual',
                      'source raw-SAR AuxiliaryExpert including multiscale/channel refinement and stride4 structural features',
                      'deep optical/auxiliary concatenation fusion, two paper Eq4-6 normalized GLMs with independent sigmoid gates, source gated TASC injection at stride4'],
          'adapters':['source ViT block taps5/11/17/20/22/23 mapped to paired R18 blocks2/4/6/7/8/8; final two adapters run sequentially after block8',
                      'six adapter widths64/128/256/512/512/512 replace1024; trainable SAR host1x1+LayerNorm tokens replace raw-SAR stride16 AuxProjector tokens',
                      'H-M3E updates optical stream and feeds later optical blocks; SAR host remains independent, supplying auxiliary tokens',
                      'native auxiliary1024 deep feature projects to512, matching deep host channel width',
                      'GLM/TASC run before common FPN64 at internal256; output1x1 projections restore64/128/256/512 interfaces',
                      'natural stride4/8/16/32 host maps replace four stride16 ViT taps and their artificial resampling',
                      'public common CE replaces ordinary paper CE+Dice+SobelBoundary objective; no fusion-specific regularizer is introduced'],
          'excluded':['DINOv3 SAT-493M weights, DINO patch/RoPE/CLS/register tokens and original UPer classifier',
                      'ordinary Dice and fixed-Sobel boundary losses under common benchmark main-CE policy'],
          'limitations':['two trainable R18 replace largely frozen DINOv3 plus auxiliary CNN; original foundation-model/PEFT benefit is not retained',
                         'tap positions and token geometry change; final two H-M3E injections are adjacent at last host block',
                         'paper GLM and source TASC transferred to pre-FPN feature refinement; not original decoder geometry',
                         'released unused AuxiliaryExpert out_gate remains computed/counted but frozen because it has no loss path',
                         'supplied paper reviewed; spatial expert and GLM reconstructed from paper because released code differs; unspecified router/GN choices disclosed, not recovered exact author details'],
          'scope':'source-pinned transfer with explicit paper spatial/GLM corrections; not original M2-DINO full-model reproduction'}
    @staticmethod
    def tokens(x):return x.flatten(2).transpose(1,2)
    def _adapt(self,index,stage,a,b):
        h,w=a.shape[-2:]
        at=self.hm3e[index](self.tokens(a),h,w,self.aux_project[stage](b))
        return at.transpose(1,2).reshape_as(a)
    def forward_features(self,encoders,optical,sar):
        self.regularizers={};self.training_auxiliaries={}
        x4,auxiliary,_=self.auxiliary(sar)
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        tapped=[];index=0
        for stage,(left,right) in enumerate(zip(encoders.opt.stages,encoders.sar.stages)):
            for local,(la,lb) in enumerate(zip(left,right)):
                a,b=la(a),lb(b)
                if local==1 or stage==3:
                    a=self._adapt(index,stage,a,b);index+=1
                    if stage==3 and local==1:
                        a=self._adapt(index,stage,a,b);index+=1
            tapped.append(a)
        if index!=6:raise RuntimeError('Expected exactly six H-M3E injections')
        auxiliary=F.interpolate(self.deep_aux_project(auxiliary),size=tapped[3].shape[-2:],mode='bilinear',align_corners=False)
        fused=self.fusion_23(torch.cat([tapped[3],auxiliary],dim=1))
        p23=self.proj_23(fused)
        p17=self.gated_lat_17(tapped[2],F.interpolate(p23,size=tapped[2].shape[-2:],mode='bilinear',align_corners=False))
        p11=self.gated_lat_11(tapped[1],F.interpolate(p17,size=tapped[1].shape[-2:],mode='bilinear',align_corners=False))
        injection=self.shallow_inject(x4)
        p5=self.proj_5(tapped[0])+F.interpolate(p11,size=tapped[0].shape[-2:],mode='bilinear',align_corners=False)+injection*self.shallow_gate(injection)
        return [layer(x) for layer,x in zip(self.output_project,(p5,p11,p17,p23))]
