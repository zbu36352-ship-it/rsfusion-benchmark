"""FTransUNet's complete fusion graph on unchanged dual ResNet18 hosts.

Author SFF, 768D 3SA/6MBA/3SA encoder, DecoderCup and segmentation head
are executed unchanged. Explicit adapters bridge host spatial/channel contracts.
This is an architectural adaptation, not a claim of original-paper accuracy.
"""
import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from rsbench_m.pyramid import ftrans_source, _source, _module


class FTransFaithful(nn.Module):
    def __init__(self, classes, cfg=None):
        super().__init__()
        cfg = dict(cfg or {})
        allowed = {'image_size', 'fusion_initialization', 'fusion_checkpoint'}
        unknown = set(cfg) - allowed
        if unknown:
            raise ValueError('Unknown FTrans options: ' + ','.join(sorted(unknown)))
        self.image_size = int(cfg.get('image_size', 256))
        if self.image_size < 64 or self.image_size % 32:
            raise ValueError('FTrans explicit square image_size must be >=64 and divisible by32')
        # Always verify the pinned bytes, even when the isolated module is cached.
        _source('ssrs', 'FTransUNet/model/vitcross_seg_modeling.py')
        _source('ssrs', 'FTransUNet/model/vit_seg_configs.py')
        res_source = _source('ssrs', 'FTransUNet/model/vit_seg_modeling_resnet_skip.py')
        native = ftrans_source()
        res = _module('ftrans_resnet', res_source)
        self.sff = nn.ModuleList([res.SqueezeAndExciteFusionAdd(c) for c in (64,64,128,512)])
        conf = copy.deepcopy(native.CONFIGS['R50-ViT-B_16'])
        conf.n_classes = int(classes)
        conf.n_skip = 3
        conf.patches.grid = (self.image_size // 16,) * 2
        self.encoder = native.Encoder(conf, False)
        self.top_project = nn.ModuleList([nn.Conv2d(512,1024,1) for _ in range(2)])
        # Original hybrid's patch_size=(1,1), input1024 -> hidden768.
        self.patch_embeddings = nn.Conv2d(1024,768,1)
        self.patch_embeddingsd = nn.Conv2d(1024,768,1)
        grid = self.image_size // 16
        self.position_embeddings = nn.Parameter(torch.zeros(1,grid*grid,768))
        self.dropout = nn.Dropout(conf.transformer.dropout_rate)
        self.skip_project = nn.ModuleList([nn.Conv2d(128,512,1),nn.Conv2d(64,256,1),nn.Conv2d(64,64,1)])
        self.decoder = native.DecoderCup(conf)
        self.segmentation_head = native.SegmentationHead(16, int(classes), kernel_size=3)
        self.metadata = {
            'identity':'FTransUNet_complete_fusion_R18_OS32_adapter',
            'source':'SHA-checked third_party_m/pyramid/ssrs/FTransUNet',
            'preserved':['four native SFF; optical-only feedback',
                         'all 12 native dual-stream blocks: 3SA/6MBA/3SA',
                         'hidden768 heads12 mlp3072; independent MBA weights',
                         'shared position embeddings and terminal token sum',
                         'native DecoderCup plus three fused skips and segmentation head'],
            'sff_locations':['prepool_stem','layer1','layer2','layer4_after_layer3'],
            'host_stage_coverage':['layer1','layer2','layer3','layer4'],
            'adaptations':['SFF channels64/64/128/512 vs64/256/512/1024',
                           'layer3+layer4 comprise the deep logical block',
                           'bilinear align_corners=False OS32-to-OS16 before tokenization',
                           'separate 512->1024 adapters before original 1024->768 embeddings',
                           'skip adapters128->512,64->256,64->64'],
            'incompatibilities':['interpolation cannot recover native OS16 encoder detail',
                                 'R50v2/GN and R18v1/BN encoders differ',
                                 'RGB/SAR replaces RGB/DSM sensor information',
                                 'R50 checkpoint backbone keys cannot load into R18'],
            'pretrained_fusion':False,
            'fusion_initialization':'author module initialization; fusion scratch',
            'new_projection_initialization':'PyTorch Conv2d default initialization',
            'checkpoint_report':None,
        }
        checkpoint = cfg.get('fusion_checkpoint')
        initialization = cfg.get('fusion_initialization','scratch')
        if checkpoint is not None:
            if initialization != 'checkpoint':
                raise ValueError('fusion_checkpoint requires fusion_initialization=checkpoint')
            self.load_fusion_checkpoint(checkpoint)
        elif initialization != 'scratch':
            raise ValueError('Fusion weights unavailable: use an explicit pinned checkpoint or scratch')

    def load_fusion_checkpoint(self, record):
        """Strict hash-checked adapted state or audited native R50+ViT NPZ subset.

        R18 weights are owned by the outer model and are never reset here. Native
        NPZ R50 keys are deliberately excluded and listed in the load report.
        """
        if not isinstance(record,dict) or not record.get('path') or not record.get('sha256'):
            raise ValueError('Fusion checkpoint requires path and full SHA256')
        unknown = set(record)-{'path','sha256','format'}
        if unknown:
            raise ValueError('Unknown fusion checkpoint fields: '+','.join(sorted(unknown)))
        path = Path(record['path'])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Fusion checkpoint missing or SHA256 mismatch')
        fmt = record.get('format','native_r50_vit_npz')
        if fmt == 'adapted_fusion_state_dict':
            state = torch.load(path,map_location='cpu',weights_only=True)
            expected = self.state_dict()
            if set(state)!=set(expected):
                raise ValueError('Adapted fusion state has missing or unexpected keys')
            if any(state[k].shape!=v.shape for k,v in expected.items()):
                raise ValueError('Adapted fusion state tensor shape mismatch')
            self.load_state_dict(state,strict=True)
            report = {'format':fmt,'path':str(path),'sha256':record['sha256'],
                      'loaded_keys':sorted(state),'missing_keys':[], 'unused_source_keys':[],
                      'random_parameters':[]}
        elif fmt == 'native_r50_vit_npz':
            report = self._load_native_npz(path,record['sha256'])
        else:
            raise ValueError('Unsupported FTrans checkpoint format: '+str(fmt))
        self.metadata['pretrained_fusion'] = True
        self.metadata['fusion_initialization'] = fmt
        self.metadata['checkpoint_report'] = report
        return report

    def _load_native_npz(self,path,digest):
        import numpy as np
        native = ftrans_source()
        # Validate every assignment before touching a model parameter; no strict=False.
        assignments=[]; used=set()
        with np.load(path,allow_pickle=False) as weights:
            def add(parameter,key,transform=lambda x:x):
                value=transform(torch.from_numpy(weights[key]))
                if value.shape!=parameter.shape:
                    raise ValueError(f'FTrans NPZ shape mismatch {key}: {tuple(value.shape)} / {tuple(parameter.shape)}')
                assignments.append((parameter,value,key));used.add(key)
            for emb in [self.patch_embeddings,self.patch_embeddingsd]:
                add(emb.weight,'embedding/kernel',lambda x:x.permute(3,2,0,1))
                add(emb.bias,'embedding/bias')
            for norm in [self.encoder.encoder_norm,self.encoder.encoder_normd]:
                add(norm.weight,'Transformer/encoder_norm/scale')
                add(norm.bias,'Transformer/encoder_norm/bias')
            for i,block in enumerate(self.encoder.layer):
                base=f'Transformer/encoderblock_{i}/'
                for stream in ['', 'd']:
                    for dest,source in [('query',native.ATTENTION_Q),('key',native.ATTENTION_K),
                                        ('value',native.ATTENTION_V),('out',native.ATTENTION_OUT)]:
                        layer=getattr(block.attn,dest+stream)
                        add(layer.weight,base+source+'/kernel',lambda x:x.reshape(768,768).t())
                        add(layer.bias,base+source+'/bias',lambda x:x.reshape(-1))
                    ffn=getattr(block,'ffn'+stream)
                    for layer,source in [(ffn.fc1,native.FC_0),(ffn.fc2,native.FC_1)]:
                        add(layer.weight,base+source+'/kernel',lambda x:x.t())
                        add(layer.bias,base+source+'/bias',lambda x:x.t())
                    for dest,source in [('attention_norm',native.ATTENTION_NORM),('ffn_norm',native.MLP_NORM)]:
                        norm=getattr(block,dest+stream)
                        add(norm.weight,base+source+'/scale')
                        add(norm.bias,base+source+'/bias')
            key='Transformer/posembed_input/pos_embedding'
            position=weights[key];used.add(key)
            if position.ndim!=3 or position.shape[0]!=1 or position.shape[2]!=768:
                raise ValueError('Invalid native position embedding')
            ntokens=position.shape[1]
            oldgrid=math.isqrt(ntokens)
            dropped_cls=False
            if oldgrid*oldgrid!=ntokens:
                oldgrid=math.isqrt(ntokens-1)
                if oldgrid*oldgrid!=ntokens-1:
                    raise ValueError('Native position embedding is not a square grid with optional CLS')
                position=position[:,1:];dropped_cls=True
            grid=self.image_size//16
            resized=oldgrid!=grid
            if resized:
                from scipy import ndimage
                # Exactly the author's interpolation choice (linear scipy zoom).
                position=ndimage.zoom(position[0].reshape(oldgrid,oldgrid,768),
                                      (grid/oldgrid,grid/oldgrid,1),order=1).reshape(1,grid*grid,768)
            if tuple(position.shape)!=tuple(self.position_embeddings.shape):
                raise ValueError('Position resize did not match the declared input grid')
            assignments.append((self.position_embeddings,torch.from_numpy(position),key))
            unused=sorted(set(weights.files)-used)
            with torch.no_grad():
                for parameter,value,_ in assignments:parameter.copy_(value)
        named={id(p):name for name,p in self.named_parameters()}
        loaded=sorted(named[id(parameter)] for parameter,_,_ in assignments)
        random=sorted(set(dict(self.named_parameters()))-set(loaded))
        return {'format':'native_r50_vit_npz','path':str(path),'sha256':digest,
                'loaded_keys':loaded,'missing_keys':[], 'unused_source_keys':unused,
                'random_parameters':random,'position_cls_removed':dropped_cls,
                'position_resize':'scipy.ndimage.zoom order1' if resized else 'none',
                'backbone_loading':'R50 keys unused; outer model loads pinned ResNet18 separately'}

    @staticmethod
    def _prepool(encoder,x):
        return encoder.stem[2](encoder.stem[1](encoder.stem[0](x)))

    def forward(self,encoders,optical,sar):
        if optical.shape[2:] != (self.image_size,self.image_size) or sar.shape[2:]!=optical.shape[2:]:
            raise ValueError('FTrans input must match explicit square image_size; no implicit position resizing')
        if optical.shape[0]!=sar.shape[0] or (optical.shape[1],sar.shape[1])!=(3,1):
            raise ValueError('FTrans expects aligned optical3/SAR1 inputs')
        if getattr(encoders,'name',None)!='resnet18':
            raise ValueError('FTrans complete adapter supports the unchanged ResNet18 host only')
        left,right=encoders.opt,encoders.sar
        a,b=self._prepool(left,optical),self._prepool(right,sar)
        a=self.sff[0](a,b); skips=[a]
        a,b=left.stem[3](a),right.stem[3](b)
        for stage in (0,1):
            a,b=left.stages[stage](a),right.stages[stage](b)
            a=self.sff[stage+1](a,b);skips.append(a)
        # Both residual stages stay in the final logical encoder block.
        for stage in (2,3):
            a,b=left.stages[stage](a),right.stages[stage](b)
        a=self.sff[3](a,b)
        size=(self.image_size//16,)*2
        a=self.top_project[0](F.interpolate(a,size=size,mode='bilinear',align_corners=False))
        b=self.top_project[1](F.interpolate(b,size=size,mode='bilinear',align_corners=False))
        x=self.dropout(self.patch_embeddings(a).flatten(2).transpose(1,2)+self.position_embeddings)
        y=self.dropout(self.patch_embeddingsd(b).flatten(2).transpose(1,2)+self.position_embeddings)
        x,y,_=self.encoder(x,y)
        features=[proj(value) for proj,value in zip(self.skip_project,reversed(skips))]
        return self.segmentation_head(self.decoder(x+y,features))