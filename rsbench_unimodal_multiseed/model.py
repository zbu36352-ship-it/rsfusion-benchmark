"""One active ResNet18 and the exact common FPNHead(width=64)."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from rsbench.model import FPNHead
from rsbench_mechanism.backbone import HostEncoder, state_hash

PROTOCOL = 'UNIMODAL_R18_FPN64_SEED101_104_BATCH16_V1'
MODALITIES = {'WHU-OPT-SAR_PAD_RGB': {'rgb', 'sar'},
              'POTSDAM_AAMANTE_RGB_NDSM': {'rgb', 'ndsm'},
              'POTSDAM_AAMANTE_RGB_NIR': {'nir'}}
RECIPE = dict(epochs=100, microbatch=16,
              accumulation_steps=1, effective_batch_size=16, batch_size=16,
              workers=2, amp=True, amp_init_scale=1024., lr=.0001,
              weight_decay=.01, grad_clip=1., train_crop=256,
              train_tail_policy='drop_last', eval_batch_size=1,
              eval_mode='tiled_nonoverlap', eval_tile_size=256,
              backbone='resnet18', head='fpn64', optimizer='AdamW',
              scheduler='poly0.9_per_successful_update', training_group='full',
              task='segmentation', label_scope='all_valid_pixels',
              opt_channels=3, sar_channels=1, loss_group='main_ce')

def validate_config(cfg):
    if type(cfg.get('seed')) is not int or cfg['seed'] not in (101,102,103,104) or type(cfg.get('init_seed')) is not int or cfg['init_seed']!=cfg['seed']:
        raise ValueError('Matching integer seed/init_seed101..104 required')
    for key, value in RECIPE.items():
        if cfg.get(key) != value:
            raise ValueError('Fixed unimodal recipe mismatch: '+key)
    if cfg.get('protocol_version') != PROTOCOL:
        raise ValueError('Explicit unimodal protocol required')
    modality = cfg.get('input_modality')
    if modality not in MODALITIES.get(cfg.get('dataset'), set()):
        raise ValueError('Dataset/modality mismatch')
    if cfg.get('method') != modality+'_single_r18_fpn64':
        raise ValueError('Explicit single-modality method required')
    if cfg.get('purpose') not in {'benchmark','graph_check'}:
        raise ValueError('Explicit purpose required')
    if cfg['purpose']=='benchmark' and not cfg.get('backbone_checkpoint'):
        raise ValueError('Pinned ImageNet weights required')
    expected_classes = 7 if cfg['dataset']=='WHU-OPT-SAR_PAD_RGB' else 6
    if cfg.get('classes') != expected_classes:
        raise ValueError('Wrong dataset class count')
    if cfg.get('mechanism') != {'image_size':256}:
        raise ValueError('Unexpected mechanism options')
    return cfg

class SingleModalModel(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        validate_config(cfg)
        self.config=copy.deepcopy(cfg)
        self.method=cfg['method']
        self.input_modality=cfg['input_modality']
        self.task='segmentation'
        channels=3 if self.input_modality=='rgb' else 1
        # Same pretrained host initialization and one-channel sum rule as fusion runs.
        self.encoder=HostEncoder('resnet18',channels,cfg['init_seed'],
                                 cfg.get('backbone_checkpoint'),cfg['purpose']=='graph_check')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg['init_seed']+2)
            self.head=FPNHead(cfg['classes'],width=64)
        self.identity=dict(track=PROTOCOL,method=self.method,input_modality=self.input_modality,
            backbone='single_standard_resnet18',head='exact_rsbench.model.FPNHead_width64',
            initial_backbone_hashes={self.input_modality:state_hash(self.encoder)},
            initial_head_hash=state_hash(self.head),backbone_checkpoint=cfg.get('backbone_checkpoint'),
            stem_rule='RGB checkpoint convolution weight sum for one-channel input',
            training_objective='common dense CE over valid pixels; no fusion losses',
            scope='single modality baseline; one encoder; no fusion or inactive encoder')

    def forward(self,optical,auxiliary):
        x=optical if self.input_modality=='rgb' else auxiliary
        channels=3 if self.input_modality=='rgb' else 1
        if x.ndim!=4 or x.shape[1]!=channels or x.shape[-2:]!=(256,256):
            raise ValueError('Wrong selected modality shape')
        size=x.shape[-2:]
        features=[]
        x=self.encoder.stem(x)
        for stage in self.encoder.stages:
            x=stage(x)
            features.append(x)
        return self.head(features,size)

    def objective_denominators(self,target):
        return {'main':int((target!=255).sum())}

    def loss_components(self,logits,target):
        valid=int((target!=255).sum())
        ce=F.cross_entropy(logits.float(),target.long(),ignore_index=255,reduction='sum') if valid else logits.float().sum()*0
        return {'main':(ce,valid,1.)}

    def loss_from_logits(self,logits,target):
        return sum(v/max(n,1)*w for v,n,w in self.loss_components(logits,target).values())

    def parameter_breakdown(self):
        return {k:{'params':sum(p.numel() for p in m.parameters()),
                   'trainable':sum(p.numel() for p in m.parameters() if p.requires_grad)}
                for k,m in [('backbone',self.encoder),('common_fpn64',self.head)]}

def build(cfg):
    return SingleModalModel(cfg)
