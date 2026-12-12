"""Shared-backbone mechanism transfers; never claim native-paper equivalence."""
import copy
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import EncoderPair, HostEncoder, WIDTHS, bchw


class BaselineSchedule(nn.Module):
    def __init__(self, method, widths):
        super().__init__()
        self.method = method
        self.regularizers = {}
        self.metadata = {'method': method, 'feedback': False, 'source': 'common controlled baseline'}
        self.projections = nn.ModuleList([nn.Conv2d(2*c, c, 1) for c in widths]) if method == 'concat' else nn.ModuleList()
    def reset(self): self.regularizers = {}
    def after_stage(self, s, a, b):
        return a, b, (a+b)/2 if self.method == 'mean' else self.projections[s](torch.cat([a,b],1))
    def readout(self, optical, sar, z): return z


def make_schedule(method, widths, cfg, backbone):
    if method in {'mean', 'concat'}: return BaselineSchedule(method, widths)
    from .stage import build_stage
    from .pyramid import build_pyramid
    from .block import build_block
    for factory in (build_stage, build_pyramid):
        result = factory(method, widths, cfg)
        if result is not None: return result
    result = build_block(method, widths, cfg, backbone)
    if result is not None: return result
    from .scan import build_scan
    result = build_scan(method, widths, cfg)
    if result is not None: return result
    from .query import build_query
    result = build_query(method, widths, cfg)
    if result is not None: return result
    raise ValueError('Unknown mechanism; no fallback model: '+method)


class FPN64(nn.Module):
    def __init__(self, widths, classes):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c,64,1) for c in widths])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU()) for _ in widths])
        self.predict = nn.Conv2d(256,classes,1)
    def forward(self, features, size):
        values = [f(x) for f,x in zip(self.lateral,features)]
        for i in (2,1,0): values[i] = values[i] + F.interpolate(values[i+1],size=values[i].shape[-2:],mode='bilinear',align_corners=False)
        values = [F.interpolate(f(x),size=values[0].shape[-2:],mode='bilinear',align_corners=False) for f,x in zip(self.smooth,values)]
        return F.interpolate(self.predict(torch.cat(values,1)),size=size,mode='bilinear',align_corners=False)


class MechanismModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        config=copy.deepcopy(config)
        from .catalog import validate_config
        validate_config(config)
        self.config = copy.deepcopy(config)
        self.method = config['method']
        self.backbone = config.get('backbone','swin_t')
        self.task = config.get('task','segmentation')
        self.widths = WIDTHS[self.backbone]
        if self.task not in {'segmentation','patch_classification'}: raise ValueError('Unsupported explicit task')
        self.training_group = config.get('training_group','full')
        if self.training_group not in {'full','frozen'}: raise ValueError('training_group must be full or frozen')
        if config.get('opt_channels',3)!=3 or config.get('sar_channels',1)!=1:
            raise ValueError('Common task uses optical3/SAR1; no silent modality conversion')
        self.loss_group = config.get('loss_group','structure_ce')
        if self.loss_group not in {'structure_ce','mechanism_regularized','m2_sobel','mcrm'}: raise ValueError('Unimplemented training mechanism requested')
        if self.method == 'pad_reg' and self.loss_group != 'mechanism_regularized': raise ValueError('PAD-reg cannot silently drop its penalty')
        if self.method in {'pad','pad_struct'} and self.loss_group != 'structure_ce': raise ValueError('Use explicit pad_reg identity for PAD constraint')
        seed = config.get('init_seed',config.get('seed',2026))
        pretrained = config.get('backbone_checkpoint')
        diagnostic = config.get('purpose') == 'graph_check'
        if self.method in {'rgb','sar'}:
            self.encoder = HostEncoder(self.backbone,3 if self.method=='rgb' else 1,seed,pretrained,diagnostic)
            from .backbone import state_hash
            self.initial_hashes = {self.method: state_hash(self.encoder)}
            self.schedule = None
        else:
            self.encoders = EncoderPair(self.backbone,seed,pretrained,diagnostic)
            self.initial_hashes = self.encoders.initial_hashes
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+100)
                schedule_cfg=copy.deepcopy(config.get('mechanism',{}))
                schedule_cfg.pop('mcrm',None);schedule_cfg.pop('mcrm_options',None)
                self.schedule = make_schedule(self.method,self.widths,schedule_cfg,self.backbone)
        if self.task == 'patch_classification' and self.method not in {'mft_query','mean','concat','rgb','sar'}:
            raise ValueError('Patch table only contains explicit compatible patch readout models')
        if self.method == 'mft_query' and self.task != 'patch_classification': raise ValueError('MFT query is patch-only; CLS cannot be broadcast as segmentation')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+200)
            self.head = FPN64(self.widths,config['classes']) if self.task=='segmentation' else nn.Linear(self.widths[-1],config['classes'])
        self.mcrm = None
        if self.loss_group=='mcrm':
            from .mcrm import MCRMSupplement
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+300)
                self.mcrm=MCRMSupplement(self.widths,config['classes'],FPN64,config.get('mechanism',{}).get('mcrm_options',{}))
        self.frozen = self.training_group == 'frozen'
        if self.frozen:
            for p in self.base_encoders().parameters(): p.requires_grad_(False)
        self.aux_loss = torch.tensor(0.)
        from .catalog import CATALOG, IMPLEMENTATION_VERSION
        counts={'encoders':sum(p.numel() for p in self.base_encoders().parameters()),
                'fusion_schedule':sum(p.numel() for p in self.schedule.parameters()) if self.schedule is not None else 0,
                'task_head':sum(p.numel() for p in self.head.parameters())}
        counts['total']=sum(counts.values())
        counts['trainable']=sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.identity = {
            'implementation_version':IMPLEMENTATION_VERSION,
            'display_name':CATALOG[self.method].paper,'mechanism_group':CATALOG[self.method].group,
            'parameter_counts':counts,'parameter_scope':'registered parameters; includes author unused branches; not FLOPs or active parameter count',
            'normalization_contract':'source-adjacent stage LN is part of named transfer, not a universal host modification',
            'physical_batch':config.get('microbatch',2),'effective_batch':config.get('effective_batch_size',16),
            'BN_scope':'running statistics use physical microbatch, not accumulated effective batch',
            'inference_path':'published operator evaluation includes PAD penalty reduction when PAD selected',
            'track':'shared_backbone_mechanism_transfer', 'method':self.method,'backbone':self.backbone,
            'task':self.task,'head':'FPN64' if self.task=='segmentation' else 'common Linear(C4,K)',
            'training_group':self.training_group,'loss_group':self.loss_group,
            'initial_backbone_hashes':self.initial_hashes,'stem_rule':'RGB weight sum to SAR1',
            'init_seed':seed,'initialization_policy':'fixed' if 'init_seed' in config else 'run_seed',
            'pretrained':pretrained,'adaptation':getattr(self.schedule,'metadata',getattr(self.schedule,'manifest',{})),
            'training_supplement':getattr(self.mcrm,'manifest',None),
            'scope':'Adapted mechanisms; not complete native-paper model reproduction'}
        self.train(True)

    def base_encoders(self): return self.encoders if hasattr(self,'encoders') else self.encoder

    def train(self, mode=True):
        super().train(mode)
        if getattr(self,'frozen',False): self.base_encoders().eval()
        return self

    def _single_features(self, optical, sar):
        x = self.encoder.stem(optical if self.method=='rgb' else sar)
        features=[]
        for s,stage in enumerate(self.encoder.stages):
            x=stage(x);features.append(bchw(x) if self.backbone=='swin_t' else x)
            if self.backbone=='swin_t' and s<3: x=self.encoder.downsamples[s](x)
        return features

    def forward(self, optical, sar):
        if self.mcrm is not None: optical,sar=self.mcrm.preprocess_inputs(optical,sar)
        if self.schedule is None: features=self._single_features(optical,sar)
        else:
            self.schedule.reset()
            if hasattr(self.schedule,'set_inputs'): self.schedule.set_inputs(optical,sar)
            capture=None if self.mcrm is None else lambda a,b,z:self.mcrm.cache_auxiliary(a,b,optical.shape[-2:])
            features=self.encoders(optical,sar,self.schedule,capture=capture)
        self.aux_loss = optical.new_zeros(())
        regularizers = getattr(self.schedule,'regularizers',{})
        if self.loss_group == 'mechanism_regularized':
            if not regularizers: raise ValueError('Regularized group requested but no audited regularizers produced')
            self.aux_loss = sum(regularizers.values())
        if self.task=='segmentation': return self.head(features,optical.shape[-2:])
        if self.schedule is not None and hasattr(self.schedule,'classification_readout'):
            # Query schedules expose features after shared encoder computation.
            vector=self.schedule.classification_readout_from_features(features)
        else: vector=features[-1].mean((-2,-1))
        if vector.shape != (optical.shape[0],self.widths[-1]): raise ValueError('Invalid explicit patch readout')
        return self.head(vector)

    def loss_from_logits(self, logits, target):
        if logits.ndim != (4 if self.task=='segmentation' else 2): raise ValueError('Task/logit mismatch')
        valid = target != 255
        ce = F.cross_entropy(logits,target.long(),ignore_index=255) if valid.any() else logits.sum()*0
        loss=ce+self.aux_loss
        if self.mcrm is not None:loss=loss+self.mcrm.loss(logits,target)
        if self.loss_group=='m2_sobel':
            if self.method!='m2_hm3e_glm': raise ValueError('Sobel supplement is named for M2 adaptation only')
            from .objectives import m2_sobel
            loss=loss+0.5*m2_sobel(logits,target)
        return loss


def build(config): return MechanismModel(config)
