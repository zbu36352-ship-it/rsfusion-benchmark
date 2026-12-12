"""Shared-host stage mechanisms, loaded from SHA-checked author AST bodies.

This is a declared adaptation, never an original complete-model reproduction.
Callbacks consume BCHW states independently of the host encoder's layout.
"""
import json
from torch import nn
import torch
from rsbench_m.interaction import author_classes, checked_source, module_source, SOURCES


class ASAConvModule(nn.Module):
    """Strict used subset of mmcv v2.1 ConvModule (conv->BN->ReLU6).

    Unsupported configurations fail; this is not a general mmcv replacement.
    Source reference: open-mmlab/mmcv v2.1.0 cnn/bricks/conv_module.py.
    Preserve bias='auto', BN eps/momentum, inplace ReLU6 and MSRA fan_out init.
    """
    def __init__(self, in_channels, out_channels, kernel_size, padding=0,
                 groups=1, bias='auto', norm_cfg=None, act_cfg=None):
        super().__init__()
        if norm_cfg is not None and norm_cfg != {'type': 'BN'}:
            raise ValueError('Only audited ASA BN default is supported')
        if act_cfg is not None and act_cfg != {'type': 'ReLU6'}:
            raise ValueError('Only audited ASA ReLU6 is supported')
        if bias == 'auto':
            bias = norm_cfg is None
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              padding=padding, groups=groups, bias=bias)
        if norm_cfg is not None:
            self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=.1)
        self.activate = nn.ReLU6(inplace=True) if act_cfg else nn.Identity()
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, 'bn'):
            x = self.bn(x)
        return self.activate(x)


def asa_dropout(cfg):
    if cfg.get('type') != 'Dropout' or set(cfg) != {'type', 'drop_prob'}:
        raise ValueError('Only audited torch Dropout configuration supported')
    return nn.Dropout(cfg['drop_prob'])


def asa_source():
    return author_classes('asanet/src/layers.py', ['SFM', 'MLP', 'CFM'],
                          dict(ConvModule=ASAConvModule, build_dropout=asa_dropout))


class ChannelLayerNorm(nn.LayerNorm):
    """Independent channel LayerNorm for BCHW states, eps=1e-6."""
    def __init__(self, channels):
        super().__init__(channels, eps=1e-6)
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


ALIASES = {'cmx': 'cmx', 'cmx_frm_ffm': 'cmx', 'cmx_frm+ffm': 'cmx',
           'asanet': 'asanet', 'asa_sfm_cfm': 'asanet', 'asa_sfm+cfm': 'asanet',
           'sa_gate': 'sa_gate', 'sa-gate': 'sa_gate',
           'pad': 'pad_struct', 'pad_struct': 'pad_struct', 'pad_reg': 'pad_reg',
           'mean_ln': 'mean_ln'}


class StageSchedule(nn.Module):
    def __init__(self, method, widths, cfg):
        super().__init__()
        self.method, self.widths = method, tuple(widths)
        self.feedback = cfg.get('feedback', method not in ('pad_struct', 'pad_reg', 'mean_ln'))
        if (method.startswith('pad') or method == 'mean_ln') and self.feedback:
            raise ValueError('PAD and mean_ln have no cross-modal encoder feedback')
        self.heads = tuple(cfg.get('fusion_heads', cfg.get('heads', [1, 2, 4, 8])))
        if len(widths) != 4 or any(c < 16 for c in widths):
            raise ValueError('Four positive host widths >=16 required')
        if len(self.heads) != 4 or any(h <= 0 or c % h for c, h in zip(widths, self.heads)):
            raise ValueError('Four explicit fusion heads must divide host widths')
        self.rectify = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.norm_opt, self.norm_sar = nn.ModuleList(), nn.ModuleList()
        source_method = 'pad' if method.startswith('pad') else method
        src = None if method == 'mean_ln' else (asa_source() if method == 'asanet' else module_source(source_method))
        for c, h in zip(widths, self.heads):
            if method in ('cmx', 'pad_struct', 'pad_reg', 'mean_ln'):
                self.norm_opt.append(ChannelLayerNorm(c))
                self.norm_sar.append(ChannelLayerNorm(c))
            if method == 'mean_ln':
                continue
            if method == 'cmx':
                self.rectify.append(src.FeatureRectifyModule(c, reduction=1))
                self.fuse.append(src.FeatureFusionModule(c, reduction=1, num_heads=h,
                                                         norm_layer=nn.BatchNorm2d))
            elif method == 'asanet':
                self.rectify.append(src.SFM(c, reduction=16))
                self.norm_opt.append(ChannelLayerNorm(c))
                self.norm_sar.append(ChannelLayerNorm(c))
                self.fuse.append(src.CFM(c))
            elif method == 'sa_gate':
                self.fuse.append(src.SAGate(c, c, reduction=16))
            else:
                self.fuse.append(src.PAD_module(c, penalty_weight=.1))
        self.regularizers = {}
        key = {'cmx':'cmx/models/net_utils.py', 'asanet':'asanet/src/layers.py',
               'sa_gate':'sa_gate/model/SA-Gate.nyu/net_util.py',
               'pad':'pad/src/PAD_module.py', 'mean_ln': None}[source_method]
        source_identity = {}
        if key is not None:
            checked_source(key)
            source_identity[key] = json.loads((SOURCES / 'source_manifest.json').read_text())[key]
        if method == 'cmx' or method.startswith('pad'):
            graph_key = ('cmx/models/encoders/dual_segformer.py' if method == 'cmx'
                         else 'pad/src/PAD_penalty.py')
            checked_source(graph_key)
            source_identity[graph_key] = json.loads((SOURCES / 'source_manifest.json').read_text())[graph_key]
        self.metadata = dict(scope='shared_backbone_mechanism_adaptation', method=method,
            source_identity=source_identity, widths=list(widths), feedback=self.feedback,
            implementation_version=2,
            stage_normalization=('independent channel LN eps1e-6 before FRM' if method == 'cmx' else
                                 'independent channel LN eps1e-6 before PAD' if method.startswith('pad') else
                                 'independent channel LN eps1e-6 before mean' if method == 'mean_ln' else
                                 'independent channel LN eps1e-6 after SFM' if method == 'asanet' else 'none'),
            stream_propagation=('normalized streams; no fused feedback' if method.startswith('pad') or method == 'mean_ln' else
                                'rectified normalized streams' if method == 'cmx' and self.feedback else
                                'normalized raw streams' if method in ('cmx','asanet') and not self.feedback else
                                'source updated streams' if self.feedback else 'raw streams'),
            fusion_heads=list(self.heads) if method == 'cmx' else None,
            asa_feedback_norm='independent LN2d eps1e-6 after SFM; raw LN2d on feedback-off' if method=='asanet' else None,
            pad_penalty='sum of per-stage source 0.1*MSE, no averaging' if method=='pad_reg' else None,
            changes=['host encoder and common FPN replace author encoder/head',
                     'all four host stage readouts',
                     'host channel widths; CMX fusion heads explicit adaptation'])
    def reset(self):
        self.regularizers.clear()
    def before_stage(self, stage, a, b):
        return a, b
    def after_stage(self, stage, a, b):
        if not 0 <= stage < 4 or a.shape != b.shape or a.ndim != 4 or a.shape[1] != self.widths[stage]:
            raise ValueError('Stage inputs must be matched BCHW at the declared host width')
        if self.method in ('cmx', 'pad_struct', 'pad_reg', 'mean_ln'):
            a, b = self.norm_opt[stage](a), self.norm_sar[stage](b)
        if self.method == 'mean_ln':
            return a, b, (a + b) * .5
        if self.method == 'cmx':
            aa, bb = self.rectify[stage](a, b)
            z = self.fuse[stage](aa, bb)
        elif self.method == 'asanet':
            aa, bb = self.rectify[stage](a, b)
            aa, bb = self.norm_opt[stage](aa), self.norm_sar[stage](bb)
            z = self.fuse[stage](aa, bb)
            if not self.feedback:
                # Feedback-off must not remove the author's downstream norm.
                return self.norm_opt[stage](a), self.norm_sar[stage](b), z
        elif self.method == 'sa_gate':
            (aa, bb), z = self.fuse[stage]([a, b])
        else:
            # Author real FFT path is an explicit FP32 island, including AMP.
            with torch.autocast(device_type=a.device.type, enabled=False):
                z = self.fuse[stage](a.float(), b.float())
                if self.method == 'pad_reg':
                    self.regularizers[f'pad_penalty_stage{stage}'] = self.fuse[stage].penalty_loss
            return a, b, z.to(a.dtype)
        return (aa, bb, z) if self.feedback else (a, b, z)
    def readout(self, opt_features, sar_features, z_features):
        if len(z_features) != 4 or any(z is None for z in z_features):
            raise ValueError('Stage schedule requires four computed readouts')
        return z_features


def build_stage(method, widths, cfg=None):
    canonical = ALIASES.get(method.lower())
    return StageSchedule(canonical, widths, cfg or {}) if canonical else None