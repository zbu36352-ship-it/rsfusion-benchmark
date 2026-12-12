"""Fusion innovations on a shared dual encoder and FPN64."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from rsbench.model import FPNHead
from rsbench_mechanism.backbone import EncoderPair,state_hash

PROTOCOL='INNOVATION_R18_FPN64_HOSTWIDTH_CSE_V2'
METHODS={
 'fmtunet_r18_fpn64':('mamba2_1102','FMTInnovation'),
 'mcfmamba_r18_fpn64':('mamba2_1102','MCFInnovation'),
 'fdmfnet_r18_fpn64':('frequency_1102','FDMFInnovation'),
 'msffnet_r18_fpn64':('frequency_1102','MSFFInnovation'),
 'affnet_r18_fpn64':('frequency_1102','AFFInnovation'),
 'sigma_r18_fpn64':('sigma','SigmaInnovation'),
 'taffn_r18_fpn64':('four_1031','TAFFNInnovation'),
 'mrfs_r18_fpn64':('four_1031','MRFSInnovation'),
 'miefnet_r18_fpn64':('four_1031','MIEFInnovation'),
 'cfformer_r18_fpn64':('four_1031','CFFormerInnovation'),
 'asd_r18_fpn64':('asd','ASDInnovation'),
 'ddhrnet_r18_fpn64':('five_1031','DDHRInnovation'),
 'catnet_r18_fpn64':('five_1031','CATInnovation'),
 'dcifnet_r18_fpn64':('five_1031','DCIFInnovation'),
 'mambadiffusion_r18_fpn64':('mambadiffusion','MambaDiffusionInnovation'),
 'mfnet_r18_fpn64':('foundation','MFInnovation'),
 'm2dino_r18_fpn64':('foundation','M2DINOInnovation'),
 'cmx_r18_fpn64':('stage','CMXInnovation'),
 'asanet_r18_fpn64':('stage','ASAInnovation'),
 'pad_r18_fpn64':('stage','PADInnovation'),
 'esanet_se_r18_fpn64':('stage','ESAInnovation'),
 'sagate_r18_fpn64':('stage','SAGateInnovation'),
 'cmfnet_r18_fpn64':('pyramid','CMFInnovation'),
 'ftransunet_r18_fpn64':('pyramid','FTransInnovation'),
 'multisenseseg_r18_fpn64':('special','MultiSenseInnovation'),
 'beyond_rgb_virtual_r18_fpn64':('special','BeyondInnovation'),
 'mobanet_r18_fpn64':('special','MoBaInnovation'),
 'refnet_r18_fpn64':('extended','RefInnovation'),
 'mcanet_r18_fpn64':('extended','MCAInnovation'),
 'whfnet_r18_fpn64':('extended','WHFInnovation')}
BASELINES={'concat_r18_fpn64':('baseline','ConcatInnovationBaseline')}
WIDTHS=(64,128,256,512)


def swin_methods():
    from .swin_host import METHODS as names
    return {f"{name}_swin_t_fpn64": f"{name}_r18_fpn64" for name in names}

def validate_config(cfg):
    if cfg.get('backbone') == 'swin_t':
        from .swin_host import CFFORMER_FP32, COHORT, PROTOCOL as SWIN_PROTOCOL, SEEDS, WHU_COHORT, WIDTHS as SWIN_WIDTHS
        method = swin_methods().get(cfg.get('method'))
        seed = cfg.get('seed')
        if not method or cfg.get('protocol_version') != SWIN_PROTOCOL:
            raise ValueError('Unregistered Swin-T method or protocol')
        if cfg.get('fusion_interface_widths') != list(SWIN_WIDTHS):
            raise ValueError('Swin-T requires native stage widths')
        if type(seed) is not int or seed not in SEEDS or cfg.get('init_seed') != seed:
            raise ValueError('Paired training and initialization seeds 100–104 required')
        dataset_cohort = cfg.get('dataset'), cfg.get('experiment_cohort')
        if dataset_cohort == ('POTSDAM_AAMANTE_RGB_NDSM', COHORT):
            if (cfg.get('microbatch'), cfg.get('accumulation_steps'), cfg.get('effective_batch_size')) != (16, 1, 16):
                raise ValueError('Potsdam batch16 comparison uses actual batch 16 and accumulation 1')
            if cfg.get('classes') != 6 or cfg.get('protocol') != 'POTSDAM_AAMANTE_SCENE_HOLDOUT_V1':
                raise ValueError('Potsdam six-class scene holdout required')
        elif dataset_cohort == ('WHU-OPT-SAR_PAD_RGB', WHU_COHORT):
            if cfg.get('effective_batch_size') != 16 or cfg.get('amp') is not True:
                raise ValueError('WHU Swin-T requires AMP and an effective batch of 16')
            if method == 'cfformer_r18_fpn64' and cfg.get('cfformer_precision_policy') != CFFORMER_FP32:
                raise ValueError('WHU CFFormer requires explicit FP32 FCM and FFM')
        else:
            raise ValueError('Unregistered Swin-T dataset and cohort')
        if cfg.get('train_crop') != 256 or cfg.get('eval_mode') != 'tiled_nonoverlap' or cfg.get('eval_tile_size') != 256:
            raise ValueError('Use crop-256 training and tiled evaluation')
        validate_config(dict(cfg, method=method, backbone='resnet18', protocol_version=PROTOCOL,
                             fusion_interface_widths=list(WIDTHS), seed=100, init_seed=100))
        return cfg
    if cfg.get('protocol_version')!=PROTOCOL or cfg.get('method') not in {**METHODS,**BASELINES}:
        raise ValueError('Explicit innovation-only method/protocol required; legacy configs are not converted')
    if cfg.get('fusion_interface_widths')!=list(WIDTHS):
        raise ValueError('Explicit host-width fusion interfaces64/128/256/512 required')
    if cfg.get('backbone')!='resnet18' or cfg.get('head')!='fpn64':
        raise ValueError('Standard dual ResNet18 plus exact common FPN64 required')
    if cfg.get('task')!='segmentation' or cfg.get('label_scope')!='all_valid_pixels':
        raise ValueError('Only dense segmentation, all_valid_pixels')
    if cfg.get('purpose') not in {'benchmark','graph_check'} or cfg.get('training_group') not in {'full','frozen'}:
        raise ValueError('Explicit purpose and training group required')
    if cfg['purpose']=='benchmark' and not cfg.get('backbone_checkpoint'):
        raise ValueError('Pinned actual backbone weights required')
    if isinstance(cfg.get('classes'),bool) or not isinstance(cfg.get('classes'),int) or cfg['classes']<1:
        raise ValueError('Positive integer classes required')
    if cfg.get('opt_channels')!=3 or cfg.get('sar_channels')!=1:raise ValueError('RGB3/SAR1 only')
    if cfg.get('loss_group')!='main_ce_plus_fusion_innovation':raise ValueError('Declared innovation objective required')
    if any(k in cfg for k in ('feedback','fusion_stages','class_weights','class_weight_policy','class_weights_record','loss')):
        raise ValueError('No legacy overrides, ordinary author auxiliary losses or ignored class weighting')
    if cfg.get('extra_external_encoder',False):raise ValueError('No extra pretrained encoder')
    if isinstance(cfg.get('seed'),bool) or cfg.get('seed') not in (100,2026,2027,2028):raise ValueError('Registered seeds 100/2026/2027/2028')
    for name in ('microbatch','accumulation_steps'):
        if isinstance(cfg.get(name),bool) or not isinstance(cfg.get(name),int) or cfg[name]<1:
            raise ValueError(name+' must be a positive integer')
    if cfg['microbatch']<2 or cfg.get('train_tail_policy')!='drop_last':
        raise ValueError('Native fusion pooled normalization requires local train batch>=2 and explicit drop_last')
    if cfg.get('effective_batch_size')!=cfg['microbatch']*cfg['accumulation_steps']:
        raise ValueError('Effective batch mismatch')
    if cfg['method']=='mfnet_r18_fpn64' and cfg.get('fusion_variant','MMAdapter')!='MMAdapter':
        raise ValueError('This MFNet ID explicitly implements the MMAdapter variant')
    if cfg['method']=='m2dino_r18_fpn64' and cfg.get('fusion_variant')!='PAPER_SPATIAL_GLM_V1':
        raise ValueError('M2-DINO requires explicit PAPER_SPATIAL_GLM_V1; old source-only recipes must not be relabeled')
    from .four_1031 import VARIANTS
    from .frequency_1102 import VARIANTS as FREQUENCY_VARIANTS
    from .mamba2_1102 import VARIANTS as MAMBA2_VARIANTS
    variants={**{k+'_r18_fpn64':v for k,v in MAMBA2_VARIANTS.items()},**{k+'_r18_fpn64':v for k,v in FREQUENCY_VARIANTS.items()},'sigma_r18_fpn64':'AUTHOR_CROMB_CONMB_CVSS12_R18_V1','asd_r18_fpn64':'AUTHOR_SACM5_SDA_FLATTEN_V1',**{k+'_r18_fpn64':v for k,v in VARIANTS.items()}}
    if cfg.get('cmss_pretraining') is not None:
        from .cmss_1102 import VARIANT as CMSS_VARIANT,GROUP as CMSS_GROUP
        if cfg['method']!='mcfmamba_r18_fpn64' or cfg.get('pretrained_resource_group')!=CMSS_GROUP or cfg.get('experiment_cohort')!='MCFMAMBA_CMSS100_THEN_CE100_EXTRA_BUDGET':raise ValueError('CMSS transfer requires separate explicit resource/budget cohort')
        if cfg.get('epochs')!=100 or cfg.get('microbatch')!=16 or cfg.get('seed')!=100:raise ValueError('CMSS finetune requires100epoch,B16,seed100')
        variants['mcfmamba_r18_fpn64']=CMSS_VARIANT
    if cfg['method']=='mrfs_r18_fpn64' and cfg.get('mechanism',{}).get('attention_precision')=='fp32':
        variants['mrfs_r18_fpn64']=VARIANTS['mrfs']+'_ATTN_FP32'
    if cfg['method'] in variants and cfg.get('fusion_variant')!=variants[cfg['method']]:raise ValueError('Explicit method fusion_variant required')
    opts=cfg.get('mechanism',{})
    allowed={'image_size'} | ({'input_normalization','attention_precision'} if cfg['method']=='mrfs_r18_fpn64' else set()) | ({'mcrm_ratio'} if cfg['method']=='mobanet_r18_fpn64' else set())
    if set(opts)-allowed:raise ValueError('Unknown or unimplemented mechanism switches')
    if 'attention_precision' in opts and opts['attention_precision']!='fp32':raise ValueError('MRFS attention_precision must explicitly be fp32')
    if cfg['method']=='mrfs_r18_fpn64' and opts.get('input_normalization')!=cfg.get('normalization'):raise ValueError('MRFS raw-image inversion must match dataset normalization')
    if cfg['method']=='mobanet_r18_fpn64':
        ratio=opts.get('mcrm_ratio')
        if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not 0<float(ratio)<=1 or int(cfg['microbatch']*float(ratio))<2:
            raise ValueError('Explicit MCRM ratio must activate masking of both modalities at local batch size')
    size=opts.get('image_size')
    if isinstance(size,bool) or not isinstance(size,int) or size<64 or size%32 or cfg.get('train_crop')!=size:
        raise ValueError('Declared matching square image size, multiple32 >=64 required')
    if cfg['method'] in {'miefnet_r18_fpn64','msffnet_r18_fpn64','affnet_r18_fpn64'} and size<256:raise ValueError('MIEF graph requires at least64 C4 tokens for source dilated KNN48')
    if cfg.get('optimizer')!='AdamW' or cfg.get('scheduler')!='poly0.9_per_successful_update':
        raise ValueError('Only declared AdamW/poly runtime supported')
    mode=cfg.get('eval_mode','whole')
    if mode not in {'whole','tiled_nonoverlap'}:raise ValueError('Unknown evaluation mode')
    if mode=='tiled_nonoverlap' and cfg.get('eval_tile_size')!=size:
        raise ValueError('Evaluation tile must match registered fusion spatial contract')
    from .swin_host import WHU_COHORT
    if cfg.get('experiment_cohort') in {'WHU_INNOVATION_BATCH16_V1', WHU_COHORT}:
        if cfg['experiment_cohort']=='WHU_INNOVATION_BATCH16_V1' and (cfg['microbatch'], cfg['accumulation_steps'], cfg['effective_batch_size'])!=(16,1,16):
            raise ValueError('WHU batch16 cohort requires actual16, accumulation1')
        if cfg.get('classes')!=7 or cfg.get('protocol')!='WHU_OFFICIAL_TEST_SCENE_HOLDOUT_V1':
            raise ValueError('WHU seven-class scene holdout protocol required')
        if cfg.get('label_map')!={0:255,1:0,2:1,3:2,4:3,5:4,6:5,7:6,255:255}:
            raise ValueError('WHU labels0/255 ignored and1..7 remapped to0..6 required')
        if mode!='tiled_nonoverlap' or size!=256:raise ValueError('WHU cohort requires explicit256 tiling')
    return cfg

class InnovationModel(nn.Module):
    def __init__(self,cfg):
        super().__init__();validate_config(cfg)
        self.config=copy.deepcopy(cfg);self.method=cfg['method'];self.task='segmentation'
        seed=int(cfg.get('init_seed',cfg['seed']))
        swin = cfg['backbone'] == 'swin_t'
        self.widths = tuple(cfg['fusion_interface_widths'])
        fusion_method = self.method
        if swin:
            from .swin_host import SwinEncoderPair
            self.encoders = SwinEncoderPair(seed, cfg.get('backbone_checkpoint'), cfg['purpose']=='graph_check')
            fusion_method = swin_methods()[self.method]
        else:
            self.encoders=EncoderPair('resnet18',seed,cfg.get('backbone_checkpoint'),cfg['purpose']=='graph_check')
        initial=copy.deepcopy(self.encoders.initial_hashes)
        import importlib
        module,name={**METHODS,**BASELINES}[fusion_method]
        cls=getattr(importlib.import_module('rsbench_innovation.'+module),name)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+100)
            fusion_options=copy.deepcopy(cfg['mechanism'])
            if self.method=='affnet_r18_fpn64':
                fusion_options['input_normalization']=copy.deepcopy(cfg['normalization']['opt'])
            fusion_kwargs = {'widths': self.widths} if swin else {}
            if swin and fusion_method == 'cfformer_r18_fpn64':
                from .swin_host import CFFORMER_FP32
                fusion_kwargs['fp32'] = cfg.get('cfformer_precision_policy') == CFFORMER_FP32
            self.fusion=cls(cfg['classes'],fusion_options,**fusion_kwargs)
            if fusion_kwargs.get('fp32'):
                self.fusion.metadata['numerical_variant'] = CFFORMER_FP32
            if swin:
                self.fusion.metadata['host_widths'] = list(self.widths)
                self.fusion.metadata['fusion_interface_widths'] = list(self.widths)
                self.fusion.metadata['host_transfer'] = 'Native Swin-T widths; descriptions of R18 refer to the reference implementation.'
        # Instantiate the SAME source class with the SAME seed as the old common head.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+2)
            self.head=FPNHead(cfg['classes'],width=64,in_channels=self.widths)
        if initial!={'opt':state_hash(self.encoders.opt),'sar':state_hash(self.encoders.sar)}:
            raise RuntimeError('Fusion construction overwrote host weights')
        if cfg.get('cmss_pretraining') is not None:
            from .cmss_1102 import load_transfer
            load_transfer(self,cfg)
            initial={'opt':state_hash(self.encoders.opt),'sar':state_hash(self.encoders.sar)}
        self.frozen=cfg['training_group']=='frozen'
        if self.frozen:
            for p in self.encoders.parameters():p.requires_grad_(False)
        self.aux_loss=torch.tensor(0.)
        self._mcrm_loss=None
        self.identity={'track':cfg['protocol_version'],'method':self.method,'task':'segmentation',
            'backbone':'standard_dual_swin_t' if swin else 'unchanged_standard_dual_resnet18','head':'exact_rsbench.model.FPNHead_width64',
            'fusion_interface_widths':list(self.widths),
            'initial_backbone_hashes':initial,'initial_head_hash':state_hash(self.head),
            'backbone_checkpoint':cfg.get('backbone_checkpoint'),'adaptation':self.fusion.metadata,
            'scope':'paper fusion-innovation transfer only; explicit compatibility adaptations; not native paper model',
            'fusion_initialization':'new modules initialized; no silent original backbone/fusion pretraining',
            'ordinary_author_decoders_and_heads':False,
            'training_objective':'common dense CE + explicitly retained fusion-specific innovation losses'}
        self.train(True)
    def train(self,mode=True):
        super().train(mode)
        if getattr(self,'frozen',False):self.encoders.eval()
        return self
    def _pyramid(self,features,size):
        if not isinstance(features,(list,tuple)) or len(features)!=4:
            raise ValueError('Fusion must provide exactly four standard pyramid features')
        for i,(x,c) in enumerate(zip(features,self.widths)):
            if not isinstance(x,torch.Tensor) or x.ndim!=4 or x.shape[1]!=c or x.shape[-2:]!=(size[0]//(4*2**i),size[1]//(4*2**i)):
                raise ValueError('Fusion output must have original host widths and scales')
        return features
    def forward(self,a,b):
        side=self.config['mechanism']['image_size']
        if a.ndim!=4 or b.ndim!=4 or a.shape[1]!=3 or b.shape[1]!=1 or a.shape[0]!=b.shape[0] or a.shape[-2:]!=b.shape[-2:]:
            raise ValueError('Expected aligned RGB3/SAR1 BCHW')
        if tuple(a.shape[-2:])!=(side,side):raise ValueError('Input differs from registered fixed spatial adaptation')
        if self.training and a.shape[0]<2:raise ValueError('Local training batch>=2 required before any BN mutation')
        self._mcrm_loss=None;self._aux_logits={}
        features=self._pyramid(self.fusion.forward_features(self.encoders,a,b),a.shape[-2:])
        y=self.head(features,a.shape[-2:])
        self.aux_loss=sum(getattr(self.fusion,'regularizers',{}).values(),a.new_zeros(()))
        if self.training and self.method in {'mobanet_r18_fpn64','refnet_r18_fpn64','whfnet_r18_fpn64'}:
            aux=getattr(self.fusion,'training_auxiliaries',None)
            if not isinstance(aux,dict) or set(aux)!={'opt','sar'}:
                raise RuntimeError('Fusion-specific modality training pyramids are mandatory')
            self._aux_logits={k:self.head(self._pyramid(v,a.shape[-2:]),a.shape[-2:]) for k,v in aux.items()}
        if self.training and self.method=='catnet_r18_fpn64':
            self._cascade_logits=self.head(self._pyramid(self.fusion.semantic_auxiliary,a.shape[-2:]),a.shape[-2:])
        return y
    def objective_denominators(self,target):
        result={'main':int((target!=255).sum()),'fusion':len(target)}
        if self.method in {'refnet_r18_fpn64','whfnet_r18_fpn64'}:result['specific']=result['main']
        return result
    def loss_components(self,logits,target):
        if logits.ndim!=4 or logits.shape[1]!=self.config['classes'] or logits.argmax(1).shape!=target.shape:
            raise ValueError('Dense prediction/label shape mismatch')
        target=target.long();valid=target!=255
        ce=F.cross_entropy(logits.float(),target,ignore_index=255,reduction='sum') if valid.any() else logits.float().sum()*0
        regularizer=self.aux_loss
        if self.training and self.method=='mrfs_r18_fpn64':regularizer=regularizer+self.fusion.image_loss(target)
        if self.training and self.method=='catnet_r18_fpn64':
            from .five_1031 import boundary_targets
            boundary,edge_valid=boundary_targets(target)
            edge_logits=self.fusion.edge_logits.float()
            edge=F.binary_cross_entropy_with_logits(edge_logits[:,0][edge_valid],boundary.float()[edge_valid]) if edge_valid.any() else edge_logits.sum()*0
            aux=F.cross_entropy(self._cascade_logits.float(),target,ignore_index=255,reduction='sum')/valid.sum().clamp_min(1)
            regularizer=regularizer+edge+aux
        if self.training and self.method=='mobanet_r18_fpn64':
            if set(self._aux_logits)!={'opt','sar'}:raise RuntimeError('Missing shared-head MCRM predictions')
            hard=valid & (logits.detach().argmax(1)!=target)
            hardtarget=target.masked_fill(~hard,255)
            branches=[F.cross_entropy(v.float(),hardtarget,ignore_index=255) if hard.any() else v.float().sum()*0 for v in self._aux_logits.values()]
            self._mcrm_loss=.01*sum(branches)
            regularizer=regularizer+self._mcrm_loss
        if self.training and self.method=='pad_r18_fpn64' and len(getattr(self.fusion,'regularizers',{}))!=4:
            raise RuntimeError('All four fusion-specific PAD amplitude constraints required')
        if not isinstance(regularizer,torch.Tensor) or regularizer.ndim!=0:
            raise ValueError('Fusion regularizer must be scalar')
        result={'main':(ce,int(valid.sum()),1.),'fusion':(regularizer*len(target),len(target),1.)}
        if self.training and self.method in {'refnet_r18_fpn64','whfnet_r18_fpn64'}:
            if set(self._aux_logits)!={'opt','sar'}:raise RuntimeError('Missing modality-specific predictions')
            aux=sum(F.cross_entropy(v.float(),target,ignore_index=255,reduction='sum') if valid.any() else v.float().sum()*0 for v in self._aux_logits.values())
            result['specific']=(aux,int(valid.sum()),.005 if self.method=='refnet_r18_fpn64' else .3)
        return result
    def loss_from_logits(self,logits,target):
        return sum(v/(n if n>0 else 1)*w for v,n,w in self.loss_components(logits,target).values())
    def parameter_breakdown(self):
        groups={'backbone':self.encoders,'fusion_and_interfaces':self.fusion,'common_fpn64':self.head}
        return {k:{'params':sum(p.numel() for p in m.parameters()),'trainable':sum(p.numel() for p in m.parameters() if p.requires_grad)} for k,m in groups.items()}

def build(cfg):return InnovationModel(cfg)

