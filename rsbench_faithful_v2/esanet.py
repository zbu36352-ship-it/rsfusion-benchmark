"""Complete ESANet fusion and native decoder on unchanged dual ResNet18.

The standard host is intentionally not replaced by the paper's NBt1D encoder.
Five source SE-add operators, one-way feedback, PPM, all decoder blocks and
learned upsampling/side heads are retained. Source bytes are vendored and pinned.
"""
import ast
import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

VENDOR = Path(__file__).resolve().parent / 'vendor_esanet'
ESANET_COMMIT = '820c5bb633e49e69dcd075d4330165bb540a0cc9'


def checked_esanet_source(name):
    manifest = json.loads((VENDOR / 'source_manifest.json').read_text())
    if manifest.get('repository') != 'TUI-NICR/ESANet' or manifest.get('commit') != ESANET_COMMIT:
        raise RuntimeError('Unpinned ESANet repository/commit')
    if name not in manifest['files'] or Path(name).name != name:
        raise RuntimeError('Unknown ESANet source file')
    payload = (VENDOR / name).read_bytes()
    record = manifest['files'][name]
    expected_url = f'https://raw.githubusercontent.com/TUI-NICR/ESANet/{ESANET_COMMIT}/{record["path"]}'
    if record.get('url') != expected_url or hashlib.sha256(payload).hexdigest() != record['sha256']:
        raise RuntimeError('Pinned ESANet source hash mismatch: ' + name)
    return payload.decode('utf-8-sig')


def esanet_classes(name, symbols, namespace=None):
    """Compile selected author AST bodies unchanged, replacing imports only."""
    source = checked_esanet_source(name)
    nodes = [n for n in ast.parse(source).body
             if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in symbols]
    if {n.name for n in nodes} != set(symbols):
        raise RuntimeError('Pinned ESANet symbols missing: ' + name)
    env = dict(torch=torch,nn=nn,F=F,warnings=warnings)
    env.update(namespace or {})
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR / name),'exec'),env)
    return SimpleNamespace(**env)


def esanet_source():
    # Never instantiate the original encoder; source decoder operators are exact.
    utils = esanet_classes('model_utils.py',['ConvBNAct','SqueezeAndExcitation'])
    fusion = esanet_classes('rgb_depth_fusion.py',['SqueezeAndExciteFusionAdd'],
                            {'SqueezeAndExcitation':utils.SqueezeAndExcitation})
    res = esanet_classes('resnet.py',['NonBottleneck1D'])
    context = esanet_classes('context_modules.py',['PyramidPoolingModule'],
                             {'ConvBNAct':utils.ConvBNAct})
    decoder = esanet_classes('model.py',['Decoder','DecoderModule','Upsample'],
                             {'ConvBNAct':utils.ConvBNAct,'NonBottleneck1D':res.NonBottleneck1D})
    return SimpleNamespace(utils=utils,fusion=fusion,res=res,context=context,decoder=decoder)


def validate_fusion_options(cfg):
    cfg = dict(cfg or {})
    unknown = set(cfg) - {'image_size','fusion_initialization','fusion_checkpoint'}
    if unknown:
        raise ValueError('Unknown or ignored fusion options: ' + ','.join(sorted(unknown)))
    size = int(cfg.get('image_size',256))
    if size < 64 or size % 32:
        raise ValueError('Explicit image_size must be a multiple of32 >=64')
    return cfg,size


def validate_pair(encoders,optical,sar,size,training):
    if getattr(encoders,'name',None) != 'resnet18':
        raise ValueError('Only unchanged standard dual ResNet18 is supported')
    if optical.ndim != 4 or sar.ndim != 4:
        raise ValueError('Paired inputs must be BCHW')
    if optical.shape[0] != sar.shape[0] or (optical.shape[1],sar.shape[1]) != (3,1):
        raise ValueError('Aligned optical3/SAR1 inputs required')
    if optical.shape[-2:] != (size,size) or sar.shape[-2:] != (size,size):
        raise ValueError('Input must match explicit square image_size')
    if training and optical.shape[0] < 2:
        raise ValueError('Native context/global-pool BatchNorm training requires local batch >=2')


def prepool(encoder,x):
    return encoder.stem[2](encoder.stem[1](encoder.stem[0](x)))


def configure_checkpoint(module,cfg):
    checkpoint = cfg.get('fusion_checkpoint')
    initialization = cfg.get('fusion_initialization','scratch')
    if checkpoint is None:
        if initialization != 'scratch':
            raise ValueError('Fusion checkpoint required; no silent scratch fallback')
    else:
        if initialization != 'checkpoint':
            raise ValueError('fusion_checkpoint requires fusion_initialization=checkpoint')
        load_adapted_checkpoint(module,checkpoint)


def load_adapted_checkpoint(module,record):
    """Strict full adapted-fusion state only; never feed R34/R101 into an R18."""
    allowed = {'path','sha256','format'}
    if not isinstance(record,dict) or set(record)-allowed or not record.get('path') or not record.get('sha256'):
        raise ValueError('Fusion checkpoint requires explicit path/SHA256/format')
    if record.get('format') != 'adapted_fusion_state_dict':
        raise ValueError('Only adapted_fusion_state_dict is supported; native encoder checkpoint is incompatible')
    path = Path(record['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Fusion checkpoint missing or SHA256 mismatch')
    state = torch.load(path,map_location='cpu',weights_only=True)
    expected = module.state_dict()
    if not isinstance(state,dict) or set(state) != set(expected):
        raise ValueError('Adapted fusion state has missing or unexpected keys')
    if any(not torch.is_tensor(state[k]) or state[k].shape != value.shape for k,value in expected.items()):
        raise ValueError('Adapted fusion state tensor shape mismatch')
    module.load_state_dict(state,strict=True)
    report = {'format':'adapted_fusion_state_dict','path':str(path),'sha256':record['sha256'],
              'loaded_keys':sorted(state),'missing_keys':[],'unexpected_keys':[],
              'random_parameters':[],'host_parameters_touched':False}
    module.metadata['pretrained_fusion'] = True
    module.metadata['fusion_initialization'] = 'adapted_fusion_state_dict'
    module.metadata['checkpoint_report'] = report
    return report


class ESAFaithful(nn.Module):
    def __init__(self,classes,cfg=None):
        super().__init__()
        cfg,self.image_size = validate_fusion_options(cfg)
        src = esanet_source()
        self.fusions = nn.ModuleList([src.fusion.SqueezeAndExciteFusionAdd(c)
                                     for c in (64,64,128,256,512)])
        # Author NYUv2 selected recipe: PPM (not APPM), bins1,5, decreasing
        # decoder widths and three NonBottleneck1D blocks in each decoder module.
        self.context_module = src.context.PyramidPoolingModule(512,512,bins=(1,5),
                                        upsampling_mode='nearest')
        self.skip_project = nn.ModuleList([src.utils.ConvBNAct(256,512,1),
                                          src.utils.ConvBNAct(128,256,1),
                                          src.utils.ConvBNAct(64,128,1)])
        self.decoder = src.decoder.Decoder(channels_in=512,channels_decoder=[512,256,128],
                     nr_decoder_blocks=[3,3,3],encoder_decoder_fusion='add',
                     upsampling_mode='learned-3x3-zeropad',num_classes=int(classes))
        self.auxiliary_logits = {}
        self.auxiliary_weights = {'side32':1.,'side16':1.,'side8':1.}
        self.auxiliary_target_rates = {'side32':32,'side16':16,'side8':8}
        self.metadata = {
            'identity':'ESANet_complete_fusion_standard_R18',
            'source':{'repository':'TUI-NICR/ESANet','commit':ESANET_COMMIT,
                      'manifest':str(VENDOR / 'source_manifest.json')},
            'preserved':['five independent source SE-add, reduction16',
                         'optical-only feedback at stem/layer1/layer2/layer3',
                         'native PPM bins1,5 and context nearest resize',
                         'three fused skip additions C3,C2,C1',
                         'native decoder widths512/256/128 with3NBt1D each',
                         'native learned-3x3-zeropad upsampling with author kernel initialization',
                         'three pre-upsampling side heads and final two learned upsampling stages'],
            'fusion_locations':['prepool_stem','layer1','layer2','layer3','layer4'],
            'host_widths':[64,64,128,256,512],'host_strides':[2,4,8,16,32],
            'auxiliary_target_rates':dict(self.auxiliary_target_rates),
            'auxiliary_weights':dict(self.auxiliary_weights),
            'normalization':'native BatchNorm2d; NBt1D eps1e-3 retained; host BN unchanged',
            'training_min_local_batch':2,
            'adaptations':['RGB/depth1 replaced with opticalRGB/SAR1',
                           'current standardR18 BasicBlocks replace selected R34-NBt1D encoder',
                           'new PPM sampling on declared image_size/32 grid; no fixed20x15 assumption'],
            'incompatibilities':['keeping standard R18 cannot preserve source encoder NBt1D efficiency claim',
                                 'PPM bins1,5 on8x8 do not preserve20x15 integer pooling/TensorRT export equivalence',
                                 'SAR intensity does not restore depth geometry',
                                 'native R34-NBt1D encoder checkpoint cannot load into standard R18'],
            'pretrained_fusion':False,'fusion_initialization':'native module initialization; scratch',
            'checkpoint_report':None,'pretrained_host_loading':'outer model only; SHA-pinned R18; sumRGB input weights forSAR1',
            'scope':'complete fusion transfer with disclosed interfaces, not native architecture/accuracy reproduction'}
        configure_checkpoint(self,cfg)

    def load_fusion_checkpoint(self,record):
        return load_adapted_checkpoint(self,record)

    def forward(self,encoders,optical,sar):
        self.auxiliary_logits = {}
        validate_pair(encoders,optical,sar,self.image_size,self.training)
        left,right = encoders.opt,encoders.sar
        a,b = prepool(left,optical),prepool(right,sar)
        a = self.fusions[0](a,b)
        a,b = left.stem[3](a),right.stem[3](b)
        fused = []
        for i in range(4):
            a,b = left.stages[i](a),right.stages[i](b)
            a = self.fusions[i+1](a,b)
            fused.append(a)
        features=[self.context_module(fused[3])]
        features += [proj(value) for proj,value in zip(self.skip_project,reversed(fused[:3]))]
        result = self.decoder(enc_outs=features)
        if self.training:
            logits,side8,side16,side32 = result
            self.auxiliary_logits={'side32':side32,'side16':side16,'side8':side8}
        else:
            logits=result
        return logits