"""CMFNet fusion/decoder transfer to an unchanged dual-stream ResNet18.

Author attention and decoder declarations are extracted from SHA-checked source.
This is an explicitly adapted spatial hierarchy, not native CMFNet equivalence.
"""
import ast
import re

import torch
from torch import nn
from torch.nn import functional as F

from rsbench_m.pyramid import _source, cmf_source


def _decoder_class(native):
    """Retain only the author's 25 decoder declarations, no VGG encoders."""
    tree = ast.parse(_source('ssrs', 'CMFNet/Utils/CMFNet.py'))
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CMFNet')
    init = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    selected = []
    for node in init.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Attribute) and re.fullmatch(r'conv[1-5]_[1-3]_D(?:_bn)?', target.attr):
            selected.append(node)
    if len(selected) != 25:
        raise RuntimeError('Pinned CMF decoder declaration contract changed')
    header = ast.parse('class SourceDecoder(nn.Module):\n def __init__(self, out_channels):\n  super().__init__()\n')
    header.body[0].body[0].body.extend(selected)
    namespace = dict(native.__dict__)
    exec(compile(ast.fix_missing_locations(header), '<pinned-cmf-decoder-declarations>', 'exec'), namespace)
    return namespace['SourceDecoder']


class CMFFaithful(nn.Module):
    def __init__(self, classes, cfg=None):
        super().__init__()
        cfg = dict(cfg or {})
        unknown = set(cfg) - {'image_size'}
        if unknown:
            raise ValueError('Unknown CMF adaptation options: ' + ','.join(sorted(unknown)))
        self.image_size = int(cfg.get('image_size', 256))
        if self.image_size < 64 or self.image_size % 32:
            raise ValueError('CMF requires a registered square size >=64 divisible by32')
        native = cmf_source()
        config = native.config.get_CTranS_config()
        native_widths = [64, 128, 256, 512]
        self.optical_project = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip([64, 64, 128, 256], native_widths))
        self.sar_project = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip([64, 64, 128, 256], native_widths))
        self.cross = native.ChannelTransformer_cross(config, False, self.image_size // 2, native_widths, [8, 4, 2, 1])
        self.self_attention = native.ChannelTransformer(config, False, self.image_size // 2, native_widths, [8, 4, 2, 1])
        self.cse_opt = native.CMFNet.attention(self, 512)
        self.cse_sar = native.CMFNet.attention(self, 512)
        self.top_pool = nn.MaxPool2d(2, return_indices=True)
        self.top_unpool = nn.MaxUnpool2d(2)
        self.decoder = _decoder_class(native)(int(classes))
        # Source CMFNet.weight_init uses the deprecated alias kaiming_normal.
        # The underscore spelling is the identical initializer, scoped to NEW
        # fusion/decoder modules only; the passed host is never initialized here.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
        self.metadata = {
            'method': 'cmfnet_faithful_r18', 'source': 'ssrs/CMFNet/Utils/CMFNet.py (SHA-checked)',
            'source_config': 'ssrs/CMFNet/Config.py (SHA-checked)',
            'host_stages': ['prepool_stem', 'layer1', 'layer2', 'layer3', 'layer4'],
            'host_strides': [2, 4, 8, 16, 32], 'native_strides': [1, 2, 4, 8, 16],
            'preserved': ['4 CMTrans layers', '4 MCATrans layers', '4 native heads and key[0]/value[0] reuse',
                          'native independent CSE GAP-conv-sigmoid and sum',
                          'native CSE pool/unpool indices and top residual',
                          'all 25 native decoder declarations with BN-after-ReLU order',
                          'four raw-optical plus transformer-enhanced double skips'],
            'adaptations': ['first four scales projected to native64/128/256/512',
                            'patches8/4/2/1; token grid image_size/16',
                            'four unavailable host-scale unpools replaced by bilinear align_corners=False',
                            'last H/2 logits bilinearly resized to H',
                            'return logits; native final log_softmax supplied by cross_entropy'],
            'incompatibilities': ['standard R18 stride-conv cannot provide original VGG pool indices',
                                  'host minimum stride2 loses native stride1 detail',
                                  'RGB/SAR sensors differ from original RGB/DSM'],
            'initialization': 'author Kaiming Linear only; new Conv/BN use source PyTorch defaults',
            'image_size': self.image_size, 'token_grid': self.image_size // 16,
            'full_native_equivalence': False,
        }

    @staticmethod
    def _features(host, x):
        if getattr(host, 'name', None) != 'resnet18' or len(host.stages) != 4 or len(host.stem) != 4:
            raise ValueError('CMF faithful adapter requires unchanged standard ResNet18 HostEncoder')
        x = host.stem[:3](x)
        features = [x]
        x = host.stem[3](x)
        for stage in host.stages:
            x = stage(x)
            features.append(x)
        return features

    def decode(self, raw, enhanced, top):
        """Native decoder order, with four explicitly substituted unpools."""
        pooled, indices = self.top_pool(top)
        x = self.top_unpool(pooled, indices, output_size=top.shape) + top
        decoder = self.decoder
        for name in ('5_3', '5_2', '5_1'):
            x = getattr(decoder, 'conv' + name + '_D_bn')(F.relu(getattr(decoder, 'conv' + name + '_D')(x)))
        for scale, names in ((3, ('4_3', '4_2', '4_1')), (2, ('3_3', '3_2', '3_1')),
                             (1, ('2_2', '2_1')), (0, ('1_2',))):
            x = F.interpolate(x, size=raw[scale].shape[-2:], mode='bilinear', align_corners=False)
            x = x + raw[scale] + enhanced[scale]
            for name in names:
                x = getattr(decoder, 'conv' + name + '_D_bn')(F.relu(getattr(decoder, 'conv' + name + '_D')(x)))
        return decoder.conv1_1_D(x)

    def forward(self, encoders, optical, sar):
        size = (self.image_size, self.image_size)
        if optical.ndim != 4 or sar.ndim != 4 or optical.shape[1] != 3 or sar.shape[1] != 1:
            raise ValueError('CMF requires BCHW RGB3/SAR1')
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != size or sar.shape[-2:] != size:
            raise ValueError('CMF inputs must match the explicitly registered square image_size')
        opt = self._features(encoders.opt, optical)
        aux = self._features(encoders.sar, sar)
        raw = [projection(x) for projection, x in zip(self.optical_project, opt[:4])]
        other = [projection(x) for projection, x in zip(self.sar_project, aux[:4])]
        cross = self.cross(*raw, *other)
        enhanced = self.self_attention(*cross[:4])[:4]
        top = opt[4] * self.cse_opt(opt[4]) + aux[4] * self.cse_sar(aux[4])
        return F.interpolate(self.decode(raw, enhanced, top), size=size, mode='bilinear', align_corners=False)
