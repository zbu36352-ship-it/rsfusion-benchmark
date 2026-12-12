"""CMX / ASANet native-width fusion transfers on standard dual ResNet18.

The original SHA-checked fusion operators and readout topology are retained.
Explicit P/Q channel bridges preserve native fusion widths and return feedback
to the unchanged host. These bridges do not reproduce MiT/ConvNeXt features.
V1 source, modules, and active experiments are deliberately left untouched.
"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from rsbench_m.interaction import SOURCES, author_classes, checked_source, module_source
from rsbench_mechanism.stage import ChannelLayerNorm, asa_source


HOST_WIDTHS = (64, 128, 256, 512)


def _records(*paths):
    manifest = json.loads((SOURCES / 'source_manifest.json').read_text())
    for path in paths:
        checked_source(path)
    return {path: manifest[path] for path in paths}


def _registered_size(cfg):
    cfg = dict(cfg or {})
    if set(cfg) - {'image_size'}:
        raise ValueError('Only image_size is an implemented CMX/ASA option')
    size = cfg.get('image_size', 256)
    if isinstance(size, bool) or not isinstance(size, int) or size < 64 or size % 32:
        raise ValueError('Registered image_size must be an integer multiple32 >=64')
    return size


def _require_standard_hosts(encoders):
    for name in ('opt', 'sar'):
        host = getattr(encoders, name, None)
        if host is None or getattr(host, 'name', None) != 'resnet18':
            raise ValueError('CMX/ASA transfers require standard ResNet18 HostEncoder pairs')
        if not isinstance(host.stem, nn.Sequential) or len(host.stem) != 4 or len(host.stages) != 4:
            raise ValueError('Standard R18 stem and all four stages must be retained')
        if tuple(host.stem[0].stride) != (2, 2) or host.stem[3].stride != 2:
            raise ValueError('Altered R18 sampling is not the declared standard host')
        for index, stage in enumerate(host.stages):
            stride = (1, 1) if index == 0 else (2, 2)
            if len(stage) != 2 or tuple(stage[0].conv1.stride) != stride:
                raise ValueError('R18 blocks/strides differ from the registered standard host')


class _StageTransfer(nn.Module):
    def _make_interfaces(self, native_widths):
        self.native_widths = tuple(native_widths)
        def bridge(left, right):
            return nn.Identity() if left == right else nn.Conv2d(left, right, 1)
        self.project_opt = nn.ModuleList(bridge(c, n) for c, n in zip(HOST_WIDTHS, native_widths))
        self.project_sar = nn.ModuleList(bridge(c, n) for c, n in zip(HOST_WIDTHS, native_widths))
        # Stage4 has no next encoder stage: do not create unused Q4 parameters.
        self.feedback_opt = nn.ModuleList(bridge(n, c) for n, c in zip(native_widths[:3], HOST_WIDTHS[:3]))
        self.feedback_sar = nn.ModuleList(bridge(n, c) for n, c in zip(native_widths[:3], HOST_WIDTHS[:3]))
        self.norm_opt = nn.ModuleList(ChannelLayerNorm(c) for c in native_widths)
        self.norm_sar = nn.ModuleList(ChannelLayerNorm(c) for c in native_widths)
        self.auxiliary_logits = {}
        self.auxiliary_weights = {}

    def _guard(self, encoders, optical, sar):
        if optical.ndim != 4 or sar.ndim != 4 or optical.shape[1] != 3 or sar.shape[1] != 1:
            raise ValueError('Expected BCHW RGB3/SAR1 inputs')
        size = (self.image_size, self.image_size)
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != size or sar.shape[-2:] != size:
            raise ValueError('Aligned inputs must equal registered square image_size')
        _require_standard_hosts(encoders)

    def features(self, encoders, optical, sar):
        a, b = encoders.opt.stem(optical), encoders.sar.stem(sar)
        values = []
        for index, (left, right) in enumerate(zip(encoders.opt.stages, encoders.sar.stages)):
            a, b = left(a), right(b)
            if a.shape != b.shape or a.shape[1] != HOST_WIDTHS[index]:
                raise ValueError('Host stage feature contract mismatch')
            a, b, z = self.interact(index, a, b)
            values.append(z)
        return values

    def _feedback(self, index, a, b, z):
        if index < 3:
            a, b = self.feedback_opt[index](a), self.feedback_sar[index](b)
        return a, b, z


class CMXFaithful(_StageTransfer):
    """Native MiT-B2 fusion widths/heads + author MLP512 decoder."""
    def __init__(self, classes, cfg=None):
        super().__init__()
        self.image_size = _registered_size(cfg)
        if isinstance(classes, bool) or not isinstance(classes, int) or classes < 1:
            raise ValueError('classes must be a positive integer')
        records = _records('cmx/models/net_utils.py', 'cmx/models/encoders/dual_segformer.py',
                           'cmx/models/decoders/MLPDecoder.py', 'cmx/models/builder.py',
                           'cmx/utils/init_func.py', 'cmx/config.py')
        source = module_source('cmx')
        self._make_interfaces((64, 128, 320, 512))
        self.native_heads = (1, 2, 5, 8)
        self.rectify = nn.ModuleList(source.FeatureRectifyModule(c, reduction=1, lambda_c=.5, lambda_s=.5)
                                     for c in self.native_widths)
        self.fuse = nn.ModuleList(source.FeatureFusionModule(c, reduction=1, num_heads=h, norm_layer=nn.BatchNorm2d)
                                  for c, h in zip(self.native_widths, self.native_heads))
        # The author MiT initializer visits FRMs too, not just each FFM's own
        # constructor. Reuse that exact method without allocating a MiT encoder.
        from timm.models.layers import trunc_normal_
        encoder_class = author_classes('cmx/models/encoders/dual_segformer.py', ['RGBXTransformer'],
                                        {'trunc_normal_': trunc_normal_}).RGBXTransformer
        initialize = lambda m: encoder_class._init_weights(None, m)
        for modules in (self.rectify, self.fuse, self.norm_opt, self.norm_sar):
            modules.apply(initialize)
        decoder = author_classes('cmx/models/decoders/MLPDecoder.py')
        self.head = decoder.DecoderHead(in_channels=list(self.native_widths), num_classes=classes,
                                       dropout_ratio=.1, norm_layer=nn.BatchNorm2d,
                                       embed_dim=512, align_corners=False)
        initializer = author_classes('cmx/utils/init_func.py')
        initializer.init_weight(self.head, nn.init.kaiming_normal_, nn.BatchNorm2d,
                                1e-3, .1, mode='fan_in', nonlinearity='relu')
        self.metadata = {
            'method': 'CMX-native-width-fusion-R18', 'source_identity': records,
            'native_widths': list(self.native_widths), 'host_widths': list(HOST_WIDTHS),
            'heads': list(self.native_heads), 'host_strides': [4, 8, 16, 32],
            'preserved': ['four FRMs with channel/spatial cross-modal residuals lambda_c=lambda_s=.5',
                          'independent per-stream stage LN eps1e-6 BEFORE FRM',
                          'FRM-corrected two streams feed the next stage; FFM is a separate decoder readout',
                          'author K^T V channel context, softmax(dim=-2), Q reads other-modal context',
                          'native CrossPath residual/LN and ChannelEmbed depthwise convolution',
                          'native fusion widths64/128/320/512 and heads1/2/5/8',
                          'author MLP512 decoder, concat orderC4/C3/C2/C1, dropout.1, original BN init'],
            'changes': ['both standard ResNet18 streams retain every block and sampling stride',
                        'stage3 independent P256-to320 and Q320-to256 bridges; other bridges identity',
                        'BN/ReLU host output gains a source-timed method-specific LN after projection',
                        'RGB3/SAR1 stem adapter belongs to the host; original RGB-X representations differ',
                        'final native H/4 logits bilinear align_corners=False to input size'],
            'decoder': {'type': 'author MLPDecoder', 'embedding': 512, 'dropout': .1,
                        'norm': 'BatchNorm2d eps1e-3 momentum.1', 'auxiliary': False},
            'initialization': 'source MiT initializer for NEW FRM/FFM/LN; source decoder init_weight; new P/Q PyTorch defaults; host never reinitialized',
            'incompatibilities': ['native MiT attention/overlapping patch extraction is not reproduced by R18',
                                  'Q320-to256 rank<=256; P/Q are not inverses or lossless native features',
                                  'configured native UPernet/DeepLab variants are separate choices, not this MLP default'],
            'full_native_equivalence': False, 'published_accuracy_reproduced': False,
        }

    def interact(self, index, a, b):
        a = self.norm_opt[index](self.project_opt[index](a))
        b = self.norm_sar[index](self.project_sar[index](b))
        a, b = self.rectify[index](a, b)
        return self._feedback(index, a, b, self.fuse[index](a, b))

    def forward(self, encoders, optical, sar):
        self.auxiliary_logits = {}
        self._guard(encoders, optical, sar)
        logits = self.head(self.features(encoders, optical, sar))
        return F.interpolate(logits, size=optical.shape[-2:], mode='bilinear', align_corners=False)


class ASAFaithful(_StageTransfer):
    """Native ConvNeXtV2-Tiny fusion widths + source-config UPer/FCN heads."""
    def __init__(self, classes, cfg=None):
        super().__init__()
        self.image_size = _registered_size(cfg)
        if isinstance(classes, bool) or not isinstance(classes, int) or classes < 1:
            raise ValueError('classes must be a positive integer')
        records = _records('asanet/src/layers.py', 'asanet/src/asanet.py',
                           'asanet/configs/ASANet/ASANet_convnextv2-tiny_2xb4-amp-80k_PIE-RGBS-256X256.py')
        source = asa_source()
        self._make_interfaces((96, 192, 384, 768))
        self.rectify = nn.ModuleList(source.SFM(c, reduction=16) for c in self.native_widths)
        self.fuse = nn.ModuleList(source.CFM(c, reduction=16, drop=0.) for c in self.native_widths)
        from .heads import UPerHead, FCNAuxHead
        self.head = UPerHead(in_channels=list(self.native_widths), classes=classes, channels=256,
                             pool_scales=(1, 2, 3, 6), dropout=.1, align_corners=False)
        self.aux_head = FCNAuxHead(in_channels=384, classes=classes, channels=128, dropout=.1)
        self.auxiliary_weights = {'aux': .4}
        self.metadata = {
            'method': 'ASANet-native-width-fusion-R18', 'source_identity': records,
            'native_widths': list(self.native_widths), 'host_widths': list(HOST_WIDTHS),
            'host_strides': [4, 8, 16, 32],
            'preserved': ['four SFM/CFM pairs at native96/192/384/768 widths',
                          'SFM shared GMP-difference Conv-GELU-Conv sigmoid; own-feature residual on both streams',
                          'SFM THEN independent LN2d eps1e-6 THEN CFM; normalized two-stream feedback',
                          'CFM independent channel MLP sigmoid branches then per-pixel channel softmax(dim=1)',
                          'source CFM ConvModule BN/ReLU6/depthwise and dropout locations',
                          'native-config UPer256 PPM1/2/3/6 and four-stage top-down fusion',
                          'native-config C3 FCN384-to128 auxiliary CE weight.4 during training'],
            'changes': ['P projects each host stage to native width; Q projects only the first three normalized feedback pairs to host width',
                        'retain all standard ResNet18 blocks/strides and loaded weights',
                        'source-config ConvNeXtV2 replaced; no implicit GRN or IN21K feature reproduction',
                        'RGB3/SAR1 host stem adapter replaces original three-channel auxiliary representation',
                        'bilinear align_corners=False logits to original input size'],
            'decoder': {'type': 'source-config UPerHead', 'channels': 256, 'pool_scales': [1, 2, 3, 6],
                        'dropout': .1, 'norm': 'actual SyncBatchNorm, local statistics in single-process mode',
                        'auxiliary': {'source_level': 2, 'in_channels': 384, 'channels': 128,
                                      'num_convs': 1, 'concat_input': False, 'loss_weight': .4}},
            'decoder_source': self.head.metadata,
            'auxiliary_source': self.aux_head.metadata,
            'initialization': 'source SFM PyTorch defaults and source CFM audited ConvModule initialization; source-config head initialization; new P/Q defaults; host never reinitialized',
            'paper_code_note': 'paper equation3 lists weighting term; source SFM returns own input plus weighted own input',
            'pretraining_note': 'source file names fcmae-in21k-pre/in1k-384px; current host resource must be reported separately',
            'incompatibilities': ['P/Q are new non-invertible bridges; native ConvNeXtV2 representations are not restored',
                                  'CFM GAP BatchNorm requires at least2 training samples per local process',
                                  'UPer shared implementation is a source-audited used subset, not an added FPN64'],
            'full_native_equivalence': False, 'published_accuracy_reproduced': False,
        }

    def interact(self, index, a, b):
        a, b = self.rectify[index](self.project_opt[index](a), self.project_sar[index](b))
        a, b = self.norm_opt[index](a), self.norm_sar[index](b)
        return self._feedback(index, a, b, self.fuse[index](a, b))

    def forward(self, encoders, optical, sar):
        self.auxiliary_logits = {}
        self._guard(encoders, optical, sar)
        if self.training and optical.shape[0] < 2:
            raise ValueError('ASANet source CFM GAP BatchNorm requires training local batch>=2; no silent norm substitution')
        features = self.features(encoders, optical, sar)
        logits = self.head(features)
        if self.training:
            self.auxiliary_logits = {'aux': F.interpolate(self.aux_head(features[2]),
                size=optical.shape[-2:], mode='bilinear', align_corners=False)}
        return F.interpolate(logits, size=optical.shape[-2:], mode='bilinear', align_corners=False)
