"""Own paper-specific readout; no common FPN is inserted into these graphs."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_mechanism.backbone import EncoderPair, state_hash

PROTOCOL = 'FAITHFUL_FUSION_R18_V1'
METHODS = {'cmf_full_r18','ftrans_full_r18','phf_full_r18','mft_patch_r18','mft_sliding_r18'}

def validate_config(cfg):
    if cfg.get('protocol_version') != PROTOCOL:
        raise ValueError('Explicit faithful protocol required')
    if cfg.get('method') not in METHODS or cfg.get('backbone') != 'resnet18':
        raise ValueError('Only the declared standard ResNet18 transfers are implemented')
    patch = cfg['method'] == 'mft_patch_r18'
    if cfg.get('task') != ('patch_classification' if patch else 'segmentation'):
        raise ValueError('Task incompatible with faithful method identity')
    if cfg.get('label_scope') != ('sampled_query_centers' if patch else 'all_valid_pixels'):
        raise ValueError('Label scope must explicitly match the executed queries')
    if cfg.get('head') != 'paper_specific':
        raise ValueError('Faithful transfers require paper_specific readout')
    if cfg.get('purpose') not in {'graph_check','benchmark'}:
        raise ValueError('Explicit purpose required')
    if cfg.get('purpose') == 'benchmark' and cfg.get('backbone_checkpoint') is None:
        raise ValueError('Benchmark needs pinned pretrained ResNet18; no random fallback')
    if cfg.get('loss_group') != 'structure_ce':
        raise ValueError('Only explicitly registered structure_ce is implemented')
    if cfg.get('training_group') not in {'full','frozen'}:
        raise ValueError('Invalid training group')
    if cfg.get('opt_channels',3)!=3 or cfg.get('sar_channels',1)!=1:
        raise ValueError('Declared transfer uses RGB3/SAR1')
    if cfg.get('seed',2026) not in (2026,2027,2028):
        raise ValueError('Protocol seeds are 2026/2027/2028')
    if cfg.get('optimizer','AdamW')!='AdamW' or cfg.get('scheduler','poly0.9_per_successful_update')!='poly0.9_per_successful_update':
        raise ValueError('Unimplemented optimizer/scheduler')
    forbidden={'fusion_stages','feedback','loss'}
    if any(k in cfg and cfg[k] is not None for k in forbidden) or cfg.get('extra_external_encoder',False):
        raise ValueError('Legacy switches/external encoders are not accepted')
    options=set(cfg.get('mechanism',{}))
    allowed={'image_size'}
    if cfg['method'].startswith('ftrans'):allowed|={'fusion_initialization','fusion_checkpoint'}
    if cfg['method'].startswith('mft'):allowed|={'query_patch_size','query_chunk_size'}
    if options-allowed:raise ValueError('Unknown mechanism options: '+str(options-allowed))
    size=int(cfg.get('mechanism',{}).get('image_size',256))
    if int(cfg.get('train_crop',size))!=size:
        raise ValueError('Registered crop and module size must match')
    if size<64 or size%32:raise ValueError('Explicit input size must be a multiple of32 >=64')
    if patch:
        context=int(cfg.get('mechanism',{}).get('query_patch_size',size))
        if context<64 or context%32:raise ValueError('Nondegenerate tokenizer requires patch multiple32 >=64')
        if context!=size:raise ValueError('query_patch_size must equal registered image_size/train_crop')
        q=cfg.get('query_sampling',{})
        if set(q)-{'train_queries_per_tile','eval_stride','padding','split_context','train_policy'} or not {'train_queries_per_tile','eval_stride','padding','split_context'}.issubset(q):
            raise ValueError('MFT requires complete query sampling registration')
        if q.get('train_policy','uniform_valid_pixels_with_replacement')!='uniform_valid_pixels_with_replacement':
            raise ValueError('Unimplemented query training policy')
        if q['padding']!='replicate' or q['split_context']!='within_manifest_tile_only':
            raise ValueError('Only explicit within-tile replicate context is implemented')
        if int(q['train_queries_per_tile'])<1 or int(q['eval_stride'])<1:
            raise ValueError('Query counts/stride must be positive')
    return cfg

class FaithfulModel(nn.Module):
    def __init__(self,config):
        super().__init__();validate_config(config)
        self.config=copy.deepcopy(config);self.method=config['method'];self.task=config['task']
        seed=config.get('init_seed',config.get('seed',2026))
        self.encoders=EncoderPair('resnet18',seed,config.get('backbone_checkpoint'),config['purpose']=='graph_check')
        initial=copy.deepcopy(self.encoders.initial_hashes)
        opts=copy.deepcopy(config.get('mechanism',{}))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+100)
            if self.method=='cmf_full_r18':
                from .cmf import CMFFaithful
                self.fusion=CMFFaithful(config['classes'],opts)
            elif self.method=='ftrans_full_r18':
                from .ftrans import FTransFaithful
                self.fusion=FTransFaithful(config['classes'],opts)
            elif self.method=='phf_full_r18':
                from .phf import PHFFaithful
                self.fusion=PHFFaithful(config['classes'],opts)
            else:
                from .mft import MFTFaithful
                self.fusion=MFTFaithful(config['classes'],opts,sliding=self.method=='mft_sliding_r18')
        # Fusion initialization must never overwrite loaded host weights.
        if initial!={'opt':state_hash(self.encoders.opt),'sar':state_hash(self.encoders.sar)}:
            raise RuntimeError('Fusion construction modified host weights')
        self.frozen=config['training_group']=='frozen'
        if self.frozen:
            for p in self.encoders.parameters():p.requires_grad_(False)
        self.aux_loss=torch.tensor(0.)
        self.identity={'track':PROTOCOL,'method':self.method,'task':self.task,'backbone':'standard_resnet18',
            'head':'paper_specific','initial_backbone_hashes':initial,'backbone_checkpoint':config.get('backbone_checkpoint'),
            'query_sampling':({**config.get('query_sampling',{}),'train_policy':'uniform_valid_pixels_with_replacement','augmentation':'paired_full_tile_flips_then_query','class_balance_guaranteed':False} if self.method=='mft_patch_r18' else None),
            'adaptation':self.fusion.metadata,'scope':'Complete fusion transfer with disclosed interface changes; not native whole-model or published accuracy reproduction',
            'initialization_policy':'fixed' if 'init_seed' in config else 'run_seed','init_seed':seed}
        self.train(True)
    def train(self,mode=True):
        super().train(mode)
        if getattr(self,'frozen',False):self.encoders.eval()
        return self
    def forward(self,optical,sar):
        if optical.ndim!=4 or sar.ndim!=4 or optical.shape[1]!=3 or sar.shape[1]!=1:
            raise ValueError('Expected aligned RGB3/SAR1 BCHW')
        if optical.shape[0]!=sar.shape[0] or optical.shape[2:]!=sar.shape[2:]:raise ValueError('Unaligned modalities')
        self.aux_loss=optical.new_zeros(())
        return self.fusion(self.encoders,optical,sar)
    def loss_from_logits(self,logits,target):
        expected=2 if self.task=='patch_classification' else 4
        if logits.ndim!=expected or logits.argmax(1).shape!=target.shape:raise ValueError('Task/label shape mismatch')
        return F.cross_entropy(logits,target.long(),ignore_index=255) if (target!=255).any() else logits.sum()*0

def build(config):return FaithfulModel(config)
