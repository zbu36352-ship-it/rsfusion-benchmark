"""PHFNet fusion topology on the standard dual ResNet18 host.

The SHA-pinned author SE, AMF, InstanceNorm top transform and iConvGRU are
executed directly. This is a modality/backbone adaptation, not the native
HSI network or a claim to reproduce its reported accuracy/efficiency.
"""
import torch
from torch import nn
from torch.nn import functional as F

from rsbench_m.pyramid import phf_source


class PHFFaithful(nn.Module):
    widths = (64, 128, 256, 512)

    def __init__(self, classes, cfg=None):
        super().__init__()
        cfg = dict(cfg or {})
        self.image_size = int(cfg.get('image_size', 256))
        if self.image_size < 64 or self.image_size % 32:
            raise ValueError('PHF standard R18 requires image_size divisible by32 and >=64; C4 spatial statistics must not collapse to1x1')
        if int(classes) < 1:
            raise ValueError('classes must be positive')
        mod = phf_source()  # Revalidates all three pinned source payloads.
        self.se_opt = nn.ModuleList([mod.SEBlock(c, 4) for c in self.widths])
        self.se_sar = nn.ModuleList([mod.SEBlock(c, 4) for c in self.widths])
        self.amf = nn.ModuleList([mod.NormInteraction(c) for c in self.widths])
        self.top = mod.conv1x1_bn_relu(512, 512)
        self.gru = nn.ModuleList([mod.convGRU(self.widths[i], self.widths[i-1], self.widths[i-1])
                                  for i in (3, 2, 1)])
        self.classifier = nn.Conv2d(64, int(classes), 1)
        # Scope intentionally excludes the externally owned pretrained encoders.
        # Matches the author training script: Conv2d/Linear weights only.
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
        self.metadata = {
            'method': 'phf_faithful_r18',
            'source': 'SHA-checked third_party_m/pyramid/phfnet/models/PHFNet.py; models/module/function.py; models/module/ConvGRU.py',
            'preserved': ['independent SE reduction4 per stream at all four stages',
                          'SE outputs continue into the next encoder stage',
                          'four author AMF shared-style alignments',
                          'author InstanceNorm-affine top transformation',
                          'three author single-gate coarse-to-fine iConvGRU steps',
                          'only finest H1 read by 1x1 classifier; no FPN'],
            'adaptations': ['RGB3/SAR1 standard dual ResNet18 replaces HSI/aux lightweight encoder',
                            'widths32/64/64/96 become64/128/256/512',
                            'strides1/2/4/8 become4/8/16/32',
                            'bilinear final logits resize to input extent (4x on supported inputs)'],
            'incompatibilities': ['standard R18 loses native full-resolution feature detail; output interpolation cannot restore it',
                                  'native lightweight-model parameter/GFLOPs/accuracy claims do not transfer',
                                  'new fusion weights use author Xavier; pretrained host weights are initialized separately'],
            'amf_statistics': {'variance_correction': 1, 'eps': 1e-5,
                               'paper_difference': 'paper population denominator HW; locked source uses sample variance'},
            'gru_contract': 'locked author code: x=upsampled coarse, h_t_1=fine; r*tanh(fine)+(1-r)*tanh(candidate); differs from paper eq13 retention branch',
            'initialization': 'author Xavier_uniform Conv2d/Linear weights of new fusion/head only; biases retain author/PyTorch defaults',
            'head': 'native PHF 1x1(64,K) on H1 followed by bilinear align_corners=False',
            'fusion_pretrained': False,
            'image_size': self.image_size,
        }

    def forward(self, encoders, optical, sar):
        if getattr(encoders, 'name', None) != 'resnet18':
            raise ValueError('PHFFaithful requires the standard ResNet18 EncoderPair')
        if optical.ndim != 4 or sar.ndim != 4:
            raise ValueError('Paired optical and SAR inputs must be BCHW')
        if optical.shape[1] != 3 or sar.shape[1] != 1:
            raise ValueError('Explicit host modality contract is RGB3/SAR1')
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != sar.shape[-2:]:
            raise ValueError('Paired batch and spatial extents must match')
        if optical.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError('PHF input size must match configured square image_size')
        a, b = encoders.opt.stem(optical), encoders.sar.stem(sar)
        fused = []
        for i in range(4):
            a = self.se_opt[i](encoders.opt.stages[i](a))
            b = self.se_sar[i](encoders.sar.stages[i](b))
            fused.append(self.amf[i](a, b))
            # a/b stay SE-conditioned when consumed by the following stage.
            # AMF/GRU outputs never feed back into either encoding stream.
        hidden = self.top(fused[-1])
        for cell, fine in zip(self.gru, reversed(fused[:-1])):
            hidden = F.interpolate(hidden, size=fine.shape[-2:], mode='bilinear', align_corners=False)
            hidden = cell(hidden, fine)
        return F.interpolate(self.classifier(hidden), size=optical.shape[-2:],
                             mode='bilinear', align_corners=False)
