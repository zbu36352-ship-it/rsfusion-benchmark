"""Source-pinned frequency fusion transfers; see FREQUENCY_1102.md for explicit limits."""
import ast, hashlib, json, math, sys
from pathlib import Path
from types import SimpleNamespace, MethodType
from typing import Tuple
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
_deps_path=str(Path(__file__).resolve().parents[1]/'third_party_innovation/frequency_1102/_deps')
if _deps_path not in sys.path:sys.path.insert(0,_deps_path)
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_, to_2tuple
from .stage import guard
from .five_1031 import features

WIDTHS=(64,128,256,512)
VARIANTS={'fdmfnet':'HARD_RECT_FFT_STE_BOUNDARY_MI_V2','msffnet':'AUTHOR_DB3_HBFM_MSCAM_V1','affnet':'FDF_SDA_LEARNED_VIS_HAAR_L1_V2'}
VENDOR=Path(__file__).resolve().parents[1]/'third_party_innovation/frequency_1102'
MANIFEST_SHA='b04aa916939bf929e70b788140bca9ce0d693b50c36d7111361d66e5849ce076'

def read_source(path):
    b=path.read_bytes()
    return b.decode('utf-16' if b.startswith(b'\xff\xfe') else 'utf-8-sig')

def checked(key):
    b=(VENDOR/'manifest.json').read_bytes()
    if hashlib.sha256(b).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Frequency manifest changed')
    data=json.loads(b)
    for rel,sha in data['_dependencies']['files'].items():
        if hashlib.sha256((VENDOR/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Frequency dependency changed: '+rel)
    record=data[key]
    for rel,sha in record['files'].items():
        if hashlib.sha256((VENDOR/key/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('Frequency source bytes changed: '+key+'/'+rel)
    return record

def declarations(key,rel,names,env=None):
    checked(key)
    tree=ast.parse(read_source(VENDOR/key/rel))
    # The AFF file redeclares ConvBNReLU etc: Python uses the final definition.
    nodes={n.name:n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names}
    if set(nodes)!=set(names):raise RuntimeError('Missing author declarations: '+str(set(names)-set(nodes)))
    ns=dict(torch=torch,nn=nn,F=F,math=math,Tuple=Tuple,rearrange=rearrange,partial=partial,DropPath=DropPath,trunc_normal_=trunc_normal_,to_2tuple=to_2tuple)
    if env:ns.update(env)
    exec(compile(ast.Module(body=list(nodes.values()),type_ignores=[]),str(VENDOR/key/rel),'exec'),ns)
    return SimpleNamespace(**ns)

def wavelets():
    path=str(VENDOR/'_deps')
    if path not in sys.path:sys.path.insert(0,path)
    from pytorch_wavelets import DWTForward,DWTInverse
    return DWTForward,DWTInverse

class Base(nn.Module):
    def setup(self,key,options,preserved,adaptations,limits):
        self.image_size=options['image_size'];self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':key,'fusion_variant':VARIANTS[key],'source_identity':checked(key),
            'preserved_innovations':preserved,'added_interfaces':adaptations,'incompatibilities':limits,
            'host_widths':list(WIDTHS),'host_strides':[4,8,16,32],'fusion_pretrained':False,
            'original_whole_model_equivalence':False,'scope':'source mechanism transfer to common host; not original paper whole model'}
    def start(self,encoders,a,b):
        guard(encoders,a,b,self.image_size,self.training);self.regularizers={};self.training_auxiliaries={}


def exact_attention(self,x,y=None,attn_mask=None):
    """Same dense attention, query chunks256; checkpoint only attention algebra in training."""
    if attn_mask is not None:raise ValueError('Author unused attention mask is not supported')
    B,N,C=x.shape
    q=self.q(x).reshape(B,N,self.num_heads,C//self.num_heads).permute(0,2,1,3)
    context=x if y is None else y
    kv=self.kv(context).reshape(B,-1,2,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
    k,v=kv[0],kv[1]
    def attend(q,k,v):return self.attn_drop(((q@k.transpose(-2,-1))*self.scale).softmax(-1))@v
    out=[]
    for part in q.split(256,dim=2):
        out.append(checkpoint(attend,part,k,v,use_reentrant=False) if self.training and torch.is_grad_enabled() else attend(part,k,v))
    return self.proj_drop(self.proj(torch.cat(out,dim=2).transpose(1,2).reshape(B,N,C)))

class STEFrequencyModule(nn.Module):
    """Released hard-rectangle forward with an explicit surrogate boundary gradient.

    This backward approximation is a benchmark repair, not a published formula.
    Temperature is measured in FFT bins. Evaluation never builds the soft proxy.
    """
    def __init__(self,source,temperature=1.0):
        super().__init__()
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError('Positive finite mask temperature required')
        self.conv1=source.conv1
        self.rate_conv=source.rate_conv
        self.alpha_h=source.alpha_h
        self.alpha_w=source.alpha_w
        self.temperature=float(temperature)

    def frequency_mask(self,x):
        h,w=x.shape[-2:]
        threshold=self.rate_conv(F.adaptive_avg_pool2d(x,1)).sigmoid()
        rh=(h//2)*(self.alpha_h*threshold[:,0]+(1-self.alpha_h)*threshold[:,1])
        rw=(w//2)*(self.alpha_w*threshold[:,0]+(1-self.alpha_w)*threshold[:,1])
        hard=torch.zeros_like(x)
        # Retain source rounding, integer conversion, half-open slice and even
        # Python slice behaviour outside the usual radius range, without clamps.
        for i in range(len(x)):
            ih=rh[i].detach().round().int()
            iw=rw[i].detach().round().int()
            hard[i,:,h//2-ih:h//2+ih,w//2-iw:w//2+iw]=1
        if not self.training or not torch.is_grad_enabled():
            return hard
        rows=torch.arange(h,device=x.device,dtype=x.dtype).reshape(1,1,h,1)
        cols=torch.arange(w,device=x.device,dtype=x.dtype).reshape(1,1,1,w)
        rh,rw=rh.reshape(-1,1,1,1),rw.reshape(-1,1,1,1)
        # Half-bin offsets match the source's inclusive lower/exclusive upper
        # pixel convention. Smoothness affects backward only, not forward values.
        sy=((rows-(h//2-rh-.5))/self.temperature).sigmoid()
        sy=sy*(((h//2+rh-.5)-rows)/self.temperature).sigmoid()
        sx=((cols-(w//2-rw-.5))/self.temperature).sigmoid()
        sx=sx*(((w//2+rw-.5)-cols)/self.temperature).sigmoid()
        soft=sy*sx
        return hard+(soft-soft.detach())

    def forward(self,x):
        x=self.conv1(x)
        mask=self.frequency_mask(x)
        h,w=x.shape[-2:]
        spectrum=torch.roll(torch.fft.fft2(x,norm='forward'),(h//2,w//2),dims=(-2,-1))
        def reconstruct(filtered):
            unshifted=torch.roll(filtered,(-(h//2),-(w//2)),dims=(-2,-1))
            return torch.fft.ifft2(unshifted,norm='forward').abs()
        return reconstruct(spectrum*(1-mask)),reconstruct(spectrum*mask)


class FDMFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('fdmfnet',options,
            ['eight FFT high/low modules, eight frequency-spatial enhancement modules; enhanced modality states feed next host stage',
             'four low-frequency self-attention and eight low-to-high cross-attention blocks; source query/context direction retained',
             'deepest two CLUB + learning_loss and low-frequency MINE: +0.01 CLUBsum -0.05 MINE'],
            ['MiT replaced by independent standard R18; scale3 has input/output/feedback projections256<->320 preserving native internal320 and5heads',
             'query chunks256 with checkpoint recomputation, exact global attention without spatial subsampling',
             'frequency modules and MI estimators run FP32 under outer AMP; ordinary Dice gamma0.5 removed in favour of common CE'],
            ['hard source masks preserved in forward; smooth rectangular STE backward is an explicit benchmark repair, not author-equivalent differentiation',
             'last-stage frequency-spatial gate has no downstream consumer, matching source; stored but no gradient',
             'original MiT pretrained encoder and SegFormer decoder not reproduced; inference skips training-only MI estimators'])
        freq=declarations('fdmfnet','models/frequency_modules.py',{'FrequencyModule','SpatialAttention'})
        att=declarations('fdmfnet','models/attention.py',{'DWConv','Mlp_DWConv','Mlp','SelfAttention','SelfAttentionBlock','CrossAttention','CrossAttentionBlock'})
        fusion=declarations('fdmfnet','models/encoder_agg.py',{'ConcatFusion','FrequencySpaticalFusion','Fusion'},vars(att)|vars(freq))
        self.frequency=nn.ModuleList(nn.ModuleList(STEFrequencyModule(freq.FrequencyModule(c)) for _ in range(2)) for c in (64,128,320,512))
        self.enhance=nn.ModuleList(nn.ModuleList(fusion.FrequencySpaticalFusion(c) for _ in range(2)) for c in (64,128,320,512))
        self.fuse=nn.ModuleList(fusion.Fusion(c,num_heads=h,qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-6),drop_path=d) for c,h,d in zip((64,128,320,512),(1,2,5,8),(3/40*.1,11/40*.1,38/40*.1,.1)))
        self.input_project=nn.ModuleList(nn.ModuleList(nn.Conv2d(c,d,1) if c!=d else nn.Identity() for _ in range(2)) for c,d in zip(WIDTHS,(64,128,320,512)))
        self.feedback_project=nn.ModuleList(nn.ModuleList(nn.Conv2d(d,c,1) if c!=d else nn.Identity() for _ in range(2)) for c,d in zip(WIDTHS,(64,128,320,512)))
        self.output_project=nn.ModuleList(nn.Conv2d(d,c,1) if c!=d else nn.Identity() for c,d in zip(WIDTHS,(64,128,320,512)))
        for f in self.fuse:
            for m in f.modules():
                if isinstance(m,(att.SelfAttention,att.CrossAttention)):m.forward=MethodType(exact_attention,m)
        club=declarations('fdmfnet','models/club.py',{'CLUBMean'}).CLUBMean
        mine=declarations('fdmfnet','models/mine.py',{'MINEMean'}).MINEMean
        self.club=nn.ModuleList(club(512,512) for _ in range(2));self.mine=mine(512,512)
        self.metadata['source_nondifferentiable_parameters']=[n for n,p in self.named_parameters() if n.startswith(('enhance.3.0.spatial_gate.','enhance.3.1.spatial_gate.'))]
        self.metadata.update(mask_backward='straight_through_smooth_rectangle',mask_temperature_fft_bins=1.0,
            mask_forward='source_round_int_half_open_rectangle_in_train_and_eval',
            mask_proxy_training_only=True,retired_variant='AUTHOR_FFT_FS_FEEDBACK_MI_V1')
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);a,b=encoders.opt.stem(a),encoders.sar.stem(b);out=[]
        for i,(sa,sb,fr,en,fu) in enumerate(zip(encoders.opt.stages,encoders.sar.stages,self.frequency,self.enhance,self.fuse)):
            a,b=sa(a),sb(b)
            a,b=self.input_project[i][0](a),self.input_project[i][1](b)
            with torch.autocast(a.device.type,enabled=False):
                ah,al=fr[0](a.float());bh,bl=fr[1](b.float())
            ah,al,a=en[0](a,ah,al);bh,bl,b=en[1](b,bh,bl)
            out.append(self.output_project[i](fu(ah,al,bh,bl)))
            a,b=self.feedback_project[i][0](a),self.feedback_project[i][1](b)
            if i==3 and self.training:
                with torch.autocast(a.device.type,enabled=False):
                    mi=sum(c(h.float(),l.float())+c.learning_loss(h.float(),l.float()) for c,h,l in zip(self.club,(ah,bh),(al,bl)))
                    self.regularizers={'club_minimization':.01*mi,'mine_maximization':-.05*self.mine(al.float(),bl.float()).squeeze()}
        return out

class MSFFDWT(nn.Module):
    """Device-safe exact db3/zero analysis and synthesis; source filtering along C by HW axes."""
    def __init__(self,original):
        super().__init__();DWT,IDWT=wavelets();self.analysis=DWT(J=1,mode='zero',wave='db3');self.synthesis=IDWT(mode='zero',wave='db3')
        for n in ('conv1','conv5','conv7','conv9'):setattr(self,n,getattr(original,n))
    def forward(self,x):
        with torch.autocast(x.device.type,enabled=False):
            yl,yh=self.analysis(x.float());lh,hl,hh=yh[0].unbind(2)
            out=self.synthesis((self.conv1(yl),[torch.stack([self.conv5(lh),self.conv7(hl),self.conv9(hh)],dim=2)]))
        return out.to(dtype=x.dtype)

def msff_wtm(self,x):
    B,C,H,W=x.shape;x=self.Spatial_embedding(x.reshape(B,C,-1))
    pe=self._position(C,H*W).to(device=x.device,dtype=x.dtype)
    return self.encoder(x+pe.unsqueeze(0),H,W).reshape(B,C,H,W)

class MSFFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('msffnet',options,
            ['four HBFM: RGB ConvNeXt depths1/1/3/1, DSM db3 wavelet token mixer, four learned9x9 depthwise subband filters and inverse db3',
             'source positional embeddings, three serial token pools, gated channel mixer, concat-reduce-residual projection',
             'all four MSCAM: multi-scale strip convolution spatial gate and pooled channel self attention'],
            ['ResNet50 widths256/512/1024/2048 -> public R18 widths64/128/256/512; d_embedding4096/1024/256/64 retained at input256',
             'replace hardcoded cuda0 allocations with input device, db3/zero and subband filters FP32 then restore input dtype; remove unused DWT.conv_cat, WAM.layer_norm and overwritten MSCAM BatchNorm',
             'public ordinary FPN replaced by exact common FPN64; common CE only'],
            ['public WTM applies DWT to Bx1xC xHW token lattice, not directly HxW feature planes: this source behaviour is retained and disclosed',
             'RGB+DSM design transferred to SAR on WHU; SAR and height have different physical meanings'])
        conv=declarations('msffnet','convolution_branch.py',{'LayerNorm','Block'})
        wav=declarations('msffnet','wave_branch.py',{'position_embedding','sinusoid_encoding_table','Pooling','DWT','DWConv','ChannelMixer','WAMAndChannelMixer','WTM'})
        src=declarations('msffnet','fusion.py',{'HybridAttention'}, {'WTM':wav.WTM,'ConvNextBlock':conv.Block})
        msc=declarations('msffnet','mscam.py',{'AttentionModule','SpatialAttention','MSC','MSCAM'},{'t':__import__('typing')})
        self.fuse=nn.ModuleList(src.HybridAttention(c,kernel_size=7,num_groups=g,num_heads=h,sr_ratio=s,d_embedding=(self.image_size//(4*2**i))**2,depth=d) for i,(c,g,h,s,d) in enumerate(zip(WIDTHS,(2,2,3,4),(1,2,4,8),(8,4,2,1),(1,1,3,1))))
        self.refine=nn.ModuleList(msc.MSCAM(c,head_num=1,window_size=7) for c in WIDTHS)
        for m in self.fuse:
            del m.wave.encoder.layer_norm
            m.wave.encoder.s=MSFFDWT(m.wave.encoder.s);m.wave._position=wav.sinusoid_encoding_table;m.wave.forward=MethodType(msff_wtm,m.wave)
    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);left,right=features(encoders,a,b)
        out=[]
        for f,m,x,y in zip(self.fuse,self.refine,left,right):
            out.append(m(f(x,y)))
        return out

class AFFInnovation(Base):
    def __init__(self,classes,options):
        super().__init__();self.setup('affnet',options,
            ['four FrequencyDomainFusionV2: Haar four-band analysis, per-modality band gates, sigmoid alpha0.3, cross modulation, independent3x3 band fusion and IDWT',
             'RGB four-level Haar detail extraction; decoder gates at1/8 and1/4 preserved',
             'entire feature decoder b4/p3/b3/p2/wave8/b2/p1/wave4/b1 retained at native decode width256,16heads,window8'],
            ['dual SwinV2 -> standard dual R18; parametric fusion accepts host widths; four decoder states256 projected to public64/128/256/512 before common FPN64',
             'explicit FTUNetFormerV2 frequency branch always stage2; no separate RGB-only warmup, same100epoch common training',
             'train-only 256->12 fused-decoder Haar coefficient predictor, IDWT to VIS and0.1 pixelwise channel-summed L1; input normalization inverted for target'],
            ['source train_v2 imports an earlier incompatible FTUNetFormer_v2, while implemented runnable path is later FTUNetFormerV2 with fusion_type=frequency',
             'paper defines VIS L1 but omits learned reconstruction decoder; the auxiliary coefficient predictor is an explicit local reconstruction, not an author-published head',
             'original two-stage training and Swin representation cannot be kept under common training/host; final ordinary segmentation classifier replaced'])
        DWT,IDWT=wavelets()
        freq=declarations('affnet','AFF-Net/model/freq_domain_fusion_v2.py',{'DWT','IDWT','ResolutionAlignment','FrequencyDomainFusionV2'})
        names={'WaveletExtractor','GatedWaveletFusion','ConvBNReLU','ConvBN','Conv','SeparableConvBNReLU','SeparableConvBN','SeparableConv','Mlp_decoder','GlobalLocalAttention','Block','WF','FeatureRefinementHead','Decoder'}
        src=declarations('affnet','AFF-Net/model/AFF-Net.py',names,{'DWTForward':DWT})
        self.fuse=nn.ModuleList(freq.FrequencyDomainFusionV2(c,c,c,fusion_weight=.3) for c in WIDTHS)
        self.extract=src.WaveletExtractor(3);self.reconstruct=IDWT(wave='haar')
        self.decoder=src.Decoder(encoder_channels=WIDTHS,decode_channels=256,dropout=.2,window_size=8,num_classes=classes,wavelet_rgb_chans=9)
        del self.decoder.segmentation_head;del self.decoder.up4;del self.decoder.up3
        self.project=nn.ModuleList(nn.Conv2d(256,c,1) for c in WIDTHS)
        normalization=options.get('input_normalization')
        if not isinstance(normalization,dict) or len(normalization.get('mean',[]))!=3 or len(normalization.get('std',[]))!=3:
            raise ValueError('AFF VIS reconstruction requires actual RGB normalization mean/std')
        mean=torch.tensor(normalization['mean'],dtype=torch.float32).reshape(1,3,1,1)
        std=torch.tensor(normalization['std'],dtype=torch.float32).reshape(1,3,1,1)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std>0).all():
            raise ValueError('Finite RGB means and positive standard deviations required')
        self.register_buffer('vis_mean',mean,persistent=False)
        self.register_buffer('vis_std',std,persistent=False)
        self.reconstruction_head=nn.Conv2d(256,12,1)
        self.reconstruction=None
        self.metadata.update(reconstruction_weight=.1,reconstruction_loss='mean_pixels_sum_VIS_channels_L1',
            reconstruction_head='local_train_only_1x1_256to12_LL_LH_HL_HH_then_bilinear_half_resolution_and_Haar_IDWT',
            reconstruction_target='input_VIS_detached_inverse_standardization_in_unit_intensity',
            reconstruction_head_parameters=256*12+12,
            retired_variant='AUTHOR_FDFV2_SDA_DECODER256_V1')

    def reconstruction_loss(self,fused,normalized_vis):
        """Eq.17 VIS L1; learned subband head is an explicitly added interface."""
        with torch.autocast(fused.device.type,enabled=False):
            coefficients=self.reconstruction_head(fused.float())
            coefficients=F.interpolate(coefficients,size=(normalized_vis.shape[-2]//2,normalized_vis.shape[-1]//2),mode='bilinear',align_corners=False)
            ll,lh,hl,hh=coefficients.chunk(4,dim=1)
            self.reconstruction=self.reconstruct((ll,[torch.stack((lh,hl,hh),dim=2)]))
            target=normalized_vis.detach().float()*self.vis_std+self.vis_mean
            # Paper divides by image pixels; the RGB L1 norm sums channels.
            return .1*(self.reconstruction-target).abs().sum(dim=1).mean()

    def forward_features(self,encoders,a,b):
        self.start(encoders,a,b);left,right=features(encoders,a,b)
        self.reconstruction=None
        with torch.autocast(a.device.type,enabled=False):
            _,_,details=self.extract(a.float())
        p=[m(x,y) for m,x,y in zip(self.fuse,left,right)];d=self.decoder
        x4=d.b4(d.pre_conv(p[3]));x3=d.b3(d.p3(x4,p[2]))
        x2=d.b2(d.wave_fuse_8(d.p2(x3,p[1]),details['1_8']))
        x1=d.b1(d.wave_fuse_4(d.p1(x2,p[0]),details['1_4']))
        if self.training:
            self.regularizers={'vis_wavelet_reconstruction_l1':self.reconstruction_loss(x1,a)}
        return [m(x) for m,x in zip(self.project,(x1,x2,x3,x4))]
