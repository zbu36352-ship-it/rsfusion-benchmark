"""PAD's complete four-stage Fourier graph, normalization feedback and native heads.

The release sums four already0.1weighted mean-MSE losses. The paper objective is
available under a separately named, explicit policy; no silent replacement.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.interaction import module_source,checked_source
from .heads import UPerHead,FCNAuxHead

class ChannelLN(nn.LayerNorm):
    def __init__(self,c):super().__init__(c,eps=1e-6)
    def forward(self,x):return super().forward(x.permute(0,2,3,1)).permute(0,3,1,2).contiguous()

class PADFaithful(nn.Module):
    widths=(192,384,768,1536)
    def __init__(self,classes,cfg=None):
        super().__init__();cfg=dict(cfg or {})
        if set(cfg)-{'image_size','penalty_policy'}:raise ValueError('Unknown PAD options')
        self.image_size=int(cfg.get('image_size',256))
        self.penalty_policy=cfg.get('penalty_policy','release_stage_sum')
        if self.image_size<64 or self.image_size%32:raise ValueError('PAD square image_size must be multiple32 >=64')
        if self.penalty_policy not in {'release_stage_sum','paper_scale_weighted_frobenius'}:
            raise ValueError('Explicit supported PAD penalty policy required')
        for key in ['pad/src/PAD_module.py','pad/src/PAD_penalty.py','pad/src/base_segmentor.py','pad/configs/PAD_whuoptsar.py']:
            checked_source(key)
        author=module_source('pad')
        host=(64,128,256,512)
        self.project_opt=nn.ModuleList(nn.Conv2d(a,b,1) for a,b in zip(host,self.widths))
        self.project_sar=nn.ModuleList(nn.Conv2d(a,b,1) for a,b in zip(host,self.widths))
        self.norm_opt=nn.ModuleList(ChannelLN(c) for c in self.widths)
        self.norm_sar=nn.ModuleList(ChannelLN(c) for c in self.widths)
        self.feedback_opt=nn.ModuleList(nn.Conv2d(a,b,1) for a,b in zip(self.widths[:3],host[:3]))
        self.feedback_sar=nn.ModuleList(nn.Conv2d(a,b,1) for a,b in zip(self.widths[:3],host[:3]))
        self.fuse=nn.ModuleList(author.PAD_module(c,penalty_weight=.1) for c in self.widths)
        self.head=UPerHead(self.widths,classes,channels=256,pool_scales=(1,2,3,6),dropout=.1,align_corners=False)
        self.auxiliary_head=FCNAuxHead(self.widths[2],classes,channels=128,dropout=.1)
        self.auxiliary_weights={'aux':.4};self.auxiliary_logits={};self.auxiliary_target_rates={}
        self.regularizers={}
        self.metadata={
            'source':'SHA-checked PAD module/forward/config/loss aggregation; MMSeg UPer+FCN audited subset',
            'preserved':['four SCF->rFFT->ASF/PSC->irFFT modules','both original residual additions',
              'native widths192/384/768/1536','independent stage-output LN before fusion; normalized streams continue encoding',
              'PAD output never fed back','UPer256 PPM1/2/3/6 dropout.1','C3 FCN128 auxiliary CE*.4','amplitude penalties'],
            'changes':['standard dualR18 RGB3/SAR1 in place of ConvNeXtV2-Large and repeatedSAR3',
              'P host-to-native and Q native-to-host normalized feedback projections','FP32 complete Fourier block under autocast',
              'per-task class/ignore mapping; newly initialized fusion/heads, pinned R18 weights retained'],
            'incompatibilities':['P/Q are not inverses; cannot recreate original GRN/ConvNeXt representations',
              'source FCMAE/in21k pretraining is not inherited','Fourier feature phase is not SLC phase or spatial registration'],
            'penalty_policy':self.penalty_policy,'penalty_weight_location':'0.1 inside source PAD_module exactly once',
            'release_loss':'main CE +0.4aux CE +sum_i(0.1 meanMSE_i)',
            'paper_loss':'main CE +0.4aux CE +0.1/4 sum_i alpha_i batchMeanFrobeniusSquared_i; alpha=.5,.6667,.8333,1',
            'fusion_pretrained':False,'image_size':self.image_size,
            'normalization':'original SyncBN in heads; worldsize1 uses local statistics; host BN unchanged',
            'initialization':'source PAD PyTorch defaults; new P/Q defaults and LN1/0; source-audited head initialization only'}

    def forward(self,encoders,optical,sar):
        if encoders.name!='resnet18' or optical.shape[-2:]!=(self.image_size,self.image_size):
            raise ValueError('PAD requires registered square standard R18 inputs')
        self.auxiliary_logits={};self.regularizers={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar);features=[]
        for i in range(4):
            a=encoders.opt.stages[i](a);b=encoders.sar.stages[i](b)
            aa=self.norm_opt[i](self.project_opt[i](a));bb=self.norm_sar[i](self.project_sar[i](b))
            with torch.autocast(aa.device.type,enabled=False):
                z=self.fuse[i](aa.float(),bb.float())
                weighted=self.fuse[i].penalty_loss
                if self.penalty_policy=='paper_scale_weighted_frobenius':
                    # Source MSE averages B*C*H*Wr; convert to mean_B ||.||_F^2.
                    h,w=aa.shape[-2:];weighted=weighted*(aa.shape[1]*h*(w//2+1))*(.5+i/6)/4
                self.regularizers[f'amplitude_stage{i}']=weighted
            features.append(z.to(aa.dtype))
            if i<3:
                a=self.feedback_opt[i](aa);b=self.feedback_sar[i](bb)
        if self.training:self.auxiliary_logits={'aux':self.auxiliary_head(features[2])}
        return F.interpolate(self.head(features),size=optical.shape[-2:],mode='bilinear',align_corners=False)
