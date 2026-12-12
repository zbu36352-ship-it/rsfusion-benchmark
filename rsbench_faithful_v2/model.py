"""V2: new files only, preserving active V1 code and checkpoint source locks."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_mechanism.backbone import EncoderPair,state_hash

PROTOCOL='FAITHFUL_FUSION_R18_V2'
METHODS={'pad_full_r18','pad_paperloss_r18','asanet_full_r18','cmx_full_r18','esanet_full_r18','sagate_full_r18'}

def validate_config(cfg):
    if cfg.get('protocol_version')!=PROTOCOL or cfg.get('method') not in METHODS:
        raise ValueError('Explicit V2 faithful identity required')
    if cfg.get('backbone')!='resnet18' or cfg.get('head')!='paper_specific':
        raise ValueError('Unchanged standard resnet18 and paper_specific heads required')
    if cfg.get('task')!='segmentation' or cfg.get('label_scope')!='all_valid_pixels':
        raise ValueError('Only explicit dense all_valid_pixels task implemented')
    if cfg.get('purpose') not in {'benchmark','graph_check'} or cfg.get('training_group') not in {'full','frozen'}:
        raise ValueError('Explicit purpose and training group required')
    if cfg['purpose']=='benchmark' and not cfg.get('backbone_checkpoint'):
        raise ValueError('Actual benchmark requires pinned pretrained host')
    if isinstance(cfg.get('classes'),bool) or not isinstance(cfg.get('classes'),int) or cfg['classes']<1:raise ValueError('classes must be positive integer')
    if cfg.get('train_tail_policy','drop_last')!='drop_last':raise ValueError('Explicit drop_last tail policy required for native pooled normalization')
    if int(cfg.get('microbatch',2))<2:raise ValueError('Native pooled normalization training needs microbatch>=2; accumulation is not a replacement')
    if cfg.get('seed',2026) not in (2026,2027,2028):raise ValueError('Registered seeds2026/2027/2028')
    if cfg.get('opt_channels',3)!=3 or cfg.get('sar_channels',1)!=1:raise ValueError('RGB3/SAR1 only')
    if any(k in cfg and cfg[k] is not None for k in ['feedback','fusion_stages','loss']) or cfg.get('extra_external_encoder',False):
        raise ValueError('No ignored legacy switches or extra encoders')
    expected='paper_multiscale_ce' if cfg['method']=='esanet_full_r18' else 'paper_aux_ce'
    if cfg['method'].startswith('pad_'):expected='paper_aux_amplitude'
    if cfg['method']=='cmx_full_r18':expected='structure_ce'
    if cfg.get('loss_group')!=expected:raise ValueError('Required complete source objective: '+expected)
    options=cfg.get('mechanism',{});allowed={'image_size'}
    if cfg['method'].startswith('pad_'):allowed.add('penalty_policy')
    if cfg['method'] in {'esanet_full_r18','sagate_full_r18'}:allowed|={'fusion_initialization','fusion_checkpoint'}
    if set(options)-allowed:raise ValueError('Unknown mechanism options: '+str(set(options)-allowed))
    if isinstance(options.get('image_size',256),bool) or not isinstance(options.get('image_size',256),int):raise ValueError('image_size must be integer')
    size=int(options.get('image_size',256))
    if size<64 or size%32 or size!=int(cfg.get('train_crop',size)):raise ValueError('Registered square crop >=64 multiple32 required')
    if cfg['method'].startswith('pad_'):
        policy='release_stage_sum' if cfg['method']=='pad_full_r18' else 'paper_scale_weighted_frobenius'
        if options.get('penalty_policy')!=policy:raise ValueError('PAD method/penalty policy mismatch')
    if cfg.get('optimizer','AdamW')!='AdamW' or cfg.get('scheduler','poly0.9_per_successful_update')!='poly0.9_per_successful_update':
        raise ValueError('Only declared AdamW/poly runtime supported')
    if cfg['method']!='esanet_full_r18' and any(k in cfg for k in ['class_weights','class_weight_policy','class_weights_record']):
        raise ValueError('class weight options are only implemented for ESANet; cannot silently ignore')
    if cfg['method']=='esanet_full_r18':
        w=cfg.get('class_weights')
        if cfg.get('class_weight_policy') not in {'uniform_explicit_adaptation','train_only_pinned'}:
            raise ValueError('ESANet requires explicit class_weight_policy')
        if not isinstance(w,list) or len(w)!=cfg['classes'] or any(not (float(x)>0 and float(x)<float('inf')) for x in w):
            raise ValueError('ESANet class_weights must be positive finite K-vector')
        if cfg['class_weight_policy']=='uniform_explicit_adaptation' and any(float(x)!=1 for x in w):
            raise ValueError('Uniform class policy requires all ones')
        if cfg['class_weight_policy']=='train_only_pinned':
            record=cfg.get('class_weights_record',{})
            from pathlib import Path
            import hashlib,json
            path=Path(record.get('path',''))
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=record.get('sha256'):
                raise ValueError('Train-only class weight receipt missing or hash mismatch')
            r=json.loads(path.read_text())
            if r.get('class_weights')!=w or r.get('label_scope')!='training_manifest_only':raise ValueError('Class weight provenance mismatch')
            manifest=Path(cfg.get('manifests',{}).get('train',''))
            if not manifest.is_file() or r.get('train_manifest_sha256')!=hashlib.sha256(manifest.read_bytes()).hexdigest() or r.get('data_fingerprint_sha256')!=cfg.get('data_fingerprint_sha256'):
                raise ValueError('Class weight receipt belongs to another split/data fingerprint')
    return cfg

class FaithfulModel(nn.Module):
    def __init__(self,cfg):
        super().__init__();validate_config(cfg);self.config=copy.deepcopy(cfg);self.method=cfg['method'];self.task=cfg['task']
        seed=cfg.get('init_seed',cfg.get('seed',2026))
        self.encoders=EncoderPair('resnet18',seed,cfg.get('backbone_checkpoint'),cfg['purpose']=='graph_check')
        hashes=copy.deepcopy(self.encoders.initial_hashes)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+100)
            opts=copy.deepcopy(cfg.get('mechanism',{}))
            if self.method.startswith('pad_'):
                from .pad import PADFaithful
                self.fusion=PADFaithful(cfg['classes'],opts)
            elif self.method in {'cmx_full_r18','asanet_full_r18'}:
                from .cmx_asa import CMXFaithful,ASAFaithful
                self.fusion=(CMXFaithful if self.method.startswith('cmx') else ASAFaithful)(cfg['classes'],opts)
            elif self.method=='esanet_full_r18':
                from .esanet import ESAFaithful
                self.fusion=ESAFaithful(cfg['classes'],opts)
            else:
                from .sagate import SAGateFaithful
                self.fusion=SAGateFaithful(cfg['classes'],opts)
        if hashes!={'opt':state_hash(self.encoders.opt),'sar':state_hash(self.encoders.sar)}:raise RuntimeError('Fusion reset host weights')
        self.frozen=cfg['training_group']=='frozen'
        if self.frozen:
            for p in self.encoders.parameters():p.requires_grad_(False)
        self.register_buffer('class_weights',torch.tensor(cfg.get('class_weights',[1.]*cfg['classes']),dtype=torch.float32))
        self.aux_loss=torch.tensor(0.)
        self.identity={'track':PROTOCOL,'method':self.method,'task':'segmentation','backbone':'unchanged_standard_dual_resnet18',
            'head':'paper_specific','initial_backbone_hashes':hashes,'backbone_checkpoint':cfg.get('backbone_checkpoint'),
            'adaptation':self.fusion.metadata,'class_weight_policy':cfg.get('class_weight_policy','unweighted_source_CE'),
            'training_objective':cfg['loss_group'],'scope':'complete innovative fusion transfer with explicit interface changes, not native model or published accuracy reproduction',
            'fusion_pretraining':'new modules only initialized; no original full-model checkpoint silently loaded'}
        self.train(True)
    def train(self,mode=True):
        super().train(mode)
        if getattr(self,'frozen',False):self.encoders.eval()
        return self
    def forward(self,a,b):
        if a.ndim!=4 or b.ndim!=4 or a.shape[1]!=3 or b.shape[1]!=1 or a.shape[0]!=b.shape[0] or a.shape[2:]!=b.shape[2:]:
            raise ValueError('Expected aligned RGB3/SAR1 BCHW')
        if self.training and len(a)<2:raise ValueError('Native pooled normalization requires local training batch>=2; no BN state updated')
        self.aux_loss=a.new_zeros(())
        y=self.fusion(self.encoders,a,b)
        self.aux_loss=sum(getattr(self.fusion,'regularizers',{}).values(),a.new_zeros(()))
        return y
    def _targets(self,target):
        result={'main':target.long()}
        for name in self.fusion.auxiliary_weights:
            rate=getattr(self.fusion,'auxiliary_target_rates',{}).get(name,1)
            result[name]=target.long() if rate==1 else F.interpolate(target[:,None].float(),size=(target.shape[-2]//rate,target.shape[-1]//rate),mode='nearest')[:,0].long()
        return result
    def objective_denominators(self,target):
        weights=self.class_weights.to(target.device) if self.method=='esanet_full_r18' else None
        result={}
        for name,t in self._targets(target).items():
            v=t!=255
            result[name]=float(weights[t[v]].sum()) if weights is not None else int(v.sum())
        if self.method.startswith('pad_'):result['amplitude']=len(target)
        return result
    def loss_components(self,logits,target):
        if logits.ndim!=4 or logits.argmax(1).shape!=target.shape:raise ValueError('Dense label shape mismatch')
        targets=self._targets(target);predictions={'main':logits}
        if self.training:
            aux=self.fusion.auxiliary_logits
            if set(aux)!=set(self.fusion.auxiliary_weights):raise RuntimeError('Required auxiliary supervision not executed')
            predictions.update(aux)
        weights=self.class_weights if self.method=='esanet_full_r18' else None
        denom=self.objective_denominators(target);result={}
        for name,pred in predictions.items():
            t=targets[name]
            if pred.shape[2:]!=t.shape[1:]:
                if name in getattr(self.fusion,'auxiliary_target_rates',{}):raise ValueError('ESANet side head scale mismatch')
                pred=F.interpolate(pred,size=t.shape[1:],mode='bilinear',align_corners=getattr(self.fusion,'auxiliary_align_corners',False))
            value=F.cross_entropy(pred.float(),t,weight=weights,ignore_index=255,reduction='sum') if (t!=255).any() else pred.sum()*0
            result[name]=(value,denom[name],1. if name=='main' else self.fusion.auxiliary_weights[name])
        if self.method.startswith('pad_'):
            expected={f'amplitude_stage{i}' for i in range(4)}
            if set(self.fusion.regularizers)!=expected:raise RuntimeError('Missing PAD stage penalty')
            result['amplitude']=(self.aux_loss*len(target),len(target),1.)
        return result
    def loss_from_logits(self,logits,target):
        return sum(value/(denom if denom>0 else 1)*weight for value,denom,weight in self.loss_components(logits,target).values())

def build(cfg):return FaithfulModel(cfg)
