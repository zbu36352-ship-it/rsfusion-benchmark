"""Source-checked MMSegmentation UPer/FCN forward and initialization subset.

Original UPerNet PPM + top-down FPN + concatenation bottleneck is retained.
This module is not a generic replacement for other papers' native decoders.
Classification logits stay at their native head grid; the caller resizes logits
before full-resolution CE, as MMSeg BaseDecodeHead.loss_by_feat does.
"""
from pathlib import Path
import hashlib
import inspect
import json

import torch
from torch import nn
from torch.nn import functional as F
from mmcv import __version__ as MMCV_VERSION
from mmcv.cnn import ConvModule

_VENDOR = Path(__file__).resolve().parent / 'vendor_heads'
_manifest = json.loads((_VENDOR / 'source_manifest.json').read_text())
for _name, _expected in _manifest['files_sha256'].items():
    if hashlib.sha256((_VENDOR / _name).read_bytes()).hexdigest() != _expected:
        raise RuntimeError('MMSeg decode-head source lock mismatch: '+_name)
_conv_source = Path(inspect.getsourcefile(ConvModule))
SOURCE_METADATA = {
    **_manifest,
    'mmcv_version': MMCV_VERSION,
    'mmcv_conv_module_sha256': hashlib.sha256(_conv_source.read_bytes()).hexdigest(),
    'normalization': 'actual torch SyncBatchNorm, eps1e-5 momentum0.1 affine; single-process execution uses local batch statistics; multi-process execution synchronizes only with initialized distributed group',
    'activation': 'ReLU; lateral and FPN3x3 inplace=False, PPM/bottlenecks/aux inplace=True',
    'initialization': 'MMSeg Normal(std=.01,bias=0) conv_seg; MMCV ConvModule Kaiming normal fan_out ReLU and norm weight1 bias0; direct child ConvModules reinitialized on head init as mmengine BaseModule',
    'loss_interface': 'raw low-grid logits; resize logits bilinear align_corners=False before root CE; auxiliary weight .4 applied by caller',
}
_NORM = dict(type='SyncBN', requires_grad=True)


def _conv(in_channels, channels, kernel, *, padding=0, inplace=True):
    return ConvModule(in_channels, channels, kernel, padding=padding,
                      conv_cfg=None, norm_cfg=dict(_NORM), act_cfg=dict(type='ReLU'),
                      inplace=inplace)


def _settings(channels, classes, dropout, align_corners):
    if int(channels)<1 or int(classes)<1:
        raise ValueError('Head channels/classes must be positive')
    if not 0 <= float(dropout) < 1:
        raise ValueError('dropout must be in [0,1)')
    if align_corners is not False:
        raise ValueError('Only the registered align_corners=False head contract is supported')


class _ClassifyingHead(nn.Module):
    def _classifier(self, channels, classes, dropout):
        # BaseDecodeHead creates these before constructing child ConvModules.
        self.conv_seg = nn.Conv2d(channels, classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        self.channels, self.num_classes = channels, classes
        self.align_corners = False

    def _init_head_weights(self):
        # mmengine BaseModule applies init_cfg first, then calls init_weights
        # on DIRECT children that expose it. ModuleLists/Sequentials do not.
        nn.init.normal_(self.conv_seg.weight, mean=0, std=.01)
        nn.init.constant_(self.conv_seg.bias, 0)
        for child in self.children():
            if isinstance(child, ConvModule): child.init_weights()

    def cls_seg(self, features):
        if self.dropout is not None: features = self.dropout(features)
        return self.conv_seg(features)


class _PPM(nn.ModuleList):
    def __init__(self, scales, in_channels, channels):
        super().__init__()
        self.pool_scales = tuple(scales)
        self.align_corners = False
        for scale in scales:
            self.append(nn.Sequential(nn.AdaptiveAvgPool2d(scale),
                                      _conv(in_channels, channels, 1)))

    def forward(self, x):
        return [F.interpolate(pool(x), size=x.shape[2:], mode='bilinear',
                              align_corners=False) for pool in self]


class UPerHead(_ClassifyingHead):
    """MMSeg UPerHead for four already projected native-width feature maps."""
    def __init__(self, in_channels, classes, channels=256,
                 pool_scales=(1,2,3,6), dropout=.1, align_corners=False):
        super().__init__()
        _settings(channels, classes, dropout, align_corners)
        if not isinstance(in_channels,(list,tuple)) or len(in_channels)!=4 or any(int(c)<1 for c in in_channels):
            raise ValueError('UPerHead requires four positive declared input widths')
        if not isinstance(pool_scales,(list,tuple)) or not pool_scales or any(int(s)<1 for s in pool_scales):
            raise ValueError('Invalid PPM pool scales')
        self.in_channels = tuple(int(c) for c in in_channels)
        channels, classes = int(channels), int(classes)
        self._classifier(channels, classes, float(dropout))
        self.psp_modules = _PPM(pool_scales, self.in_channels[-1], channels)
        self.bottleneck = _conv(self.in_channels[-1]+len(pool_scales)*channels, channels, 3, padding=1)
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for c in self.in_channels[:-1]:
            self.lateral_convs.append(_conv(c, channels, 1, inplace=False))
            self.fpn_convs.append(_conv(channels, channels, 3, padding=1, inplace=False))
        self.fpn_bottleneck = _conv(4*channels, channels, 3, padding=1)
        self._init_head_weights()
        self.metadata = dict(SOURCE_METADATA, head='MMSeg UPerHead',
                             channels=channels, in_channels=list(self.in_channels),
                             pool_scales=list(pool_scales), dropout=float(dropout))

    def psp_forward(self, inputs):
        x=inputs[-1]
        return self.bottleneck(torch.cat([x]+self.psp_modules(x), dim=1))

    def _forward_feature(self, inputs):
        if not isinstance(inputs,(list,tuple)) or len(inputs)!=4:
            raise ValueError('UPerHead expects exactly four BCHW feature maps')
        if any(x.ndim!=4 or x.shape[1]!=c or x.shape[0]!=inputs[0].shape[0]
               for x,c in zip(inputs,self.in_channels)):
            raise ValueError('UPerHead input batch/channel contract mismatch')
        laterals=[conv(inputs[i]) for i,conv in enumerate(self.lateral_convs)]
        laterals.append(self.psp_forward(inputs))
        for i in range(len(laterals)-1,0,-1):
            laterals[i-1]=laterals[i-1]+F.interpolate(laterals[i],size=laterals[i-1].shape[2:],
                                                   mode='bilinear',align_corners=False)
        outputs=[self.fpn_convs[i](laterals[i]) for i in range(len(laterals)-1)]
        outputs.append(laterals[-1])
        for i in range(len(outputs)-1,0,-1):
            outputs[i]=F.interpolate(outputs[i],size=outputs[0].shape[2:],
                                     mode='bilinear',align_corners=False)
        return self.fpn_bottleneck(torch.cat(outputs,dim=1))

    def forward(self, inputs):
        return self.cls_seg(self._forward_feature(inputs))


class FCNAuxHead(_ClassifyingHead):
    """MMSeg FCNHead num_convs=1, concat_input=False on selected C3.

    Accepts the C3 tensor directly, or a four-stage list (selects index2).
    """
    def __init__(self, in_channels, classes, channels=128, dropout=.1,
                 align_corners=False):
        super().__init__()
        _settings(channels, classes, dropout, align_corners)
        if int(in_channels)<1: raise ValueError('Auxiliary input width must be positive')
        self.in_channels = int(in_channels)
        channels, classes = int(channels), int(classes)
        self._classifier(channels, classes, float(dropout))
        self.num_convs=1; self.concat_input=False; self.kernel_size=3
        self.convs=nn.Sequential(_conv(self.in_channels,channels,3,padding=1))
        self._init_head_weights()
        self.metadata=dict(SOURCE_METADATA,head='MMSeg FCNHead auxiliary',num_convs=1,
                           concat_input=False,in_channels=self.in_channels,channels=channels,
                           dropout=float(dropout),feature_index=2,loss_weight=.4)

    def forward(self, inputs):
        x=inputs[2] if isinstance(inputs,(list,tuple)) else inputs
        if x.ndim!=4 or x.shape[1]!=self.in_channels:
            raise ValueError('FCNAuxHead expects selected C3 BCHW with declared channels')
        return self.cls_seg(self.convs(x))
