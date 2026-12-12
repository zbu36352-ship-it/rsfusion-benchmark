"""Pinned official interaction graphs; no implicit R18 fallback or U-code mutation.

Native means source graph, not a claim of published accuracy reproduction. Dataset,
pretraining and training protocol differences must be recorded by the caller.
"""
import ast
import functools
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / 'third_party_m' / 'interactions'


def checked_source(key):
    manifest = json.loads((SOURCES / 'source_manifest.json').read_text())
    record = manifest[key]
    path = SOURCES / key
    if not record['commit'] or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise RuntimeError('Pinned source integrity failure: ' + key)
    return path


def author_classes(key, symbols=None, namespace=None):
    """Compile unchanged function/class AST bodies; replace imports only.

    This removes optional training-framework imports, never algorithm statements.
    Source hashes are checked before every load.
    """
    path = checked_source(key)
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and (symbols is None or n.name in symbols)]
    if symbols is not None and {n.name for n in nodes} != set(symbols):
        raise RuntimeError('Missing pinned symbols: ' + key)
    env = dict(torch=torch, nn=nn, F=F, math=math, time=time,
               partial=functools.partial, functools=functools,
               logger=logging.getLogger('rsbench_m.pinned'))
    env.update(namespace or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
    return SimpleNamespace(**env)


def module_source(method):
    if method == 'cmx':
        from timm.models.layers import trunc_normal_
        return author_classes('cmx/models/net_utils.py', namespace=dict(trunc_normal_=trunc_normal_))
    if method == 'asanet':
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.drop import build_dropout
        return author_classes('asanet/src/layers.py', ['SFM', 'CFM', 'MLP'],
                              dict(ConvModule=ConvModule, build_dropout=build_dropout))
    if method == 'sa_gate':
        return author_classes('sa_gate/model/SA-Gate.nyu/net_util.py')
    if method == 'pad':
        return author_classes('pad/src/PAD_module.py')
    raise ValueError(method)


class AuthorStage(nn.Module):
    """A method-specific stage contract, usable only with declared graph adapters."""
    def __init__(self, method, channels, heads=None):
        super().__init__()
        self.method = method
        source = module_source(method)
        if method == 'cmx':
            if heads is None or channels % heads:
                raise ValueError('Explicit stage head count dividing channels is mandatory')
            self.rectify = source.FeatureRectifyModule(channels, reduction=1)
            self.fuse = source.FeatureFusionModule(channels, reduction=1,
                                                  num_heads=heads, norm_layer=nn.BatchNorm2d)
        elif method == 'asanet':
            self.rectify, self.fuse = source.SFM(channels, reduction=16), source.CFM(channels)
        elif method == 'sa_gate':
            self.fuse = source.SAGate(channels, channels, reduction=16)
        elif method == 'pad':
            self.fuse = source.PAD_module(channels)
        self.aux_loss = None

    def forward(self, a, b):
        self.aux_loss = a.new_zeros(())
        if self.method in ('cmx', 'asanet'):
            aa, bb = self.rectify(a, b)
            return aa, bb, self.fuse(aa, bb)
        if self.method == 'sa_gate':
            (aa, bb), z = self.fuse([a, b])
            return aa, bb, z
        # PAD has no feedback: fused output is never a replacement encoder state.
        with torch.autocast(device_type=a.device.type, enabled=False):
            z = self.fuse(a.float(), b.float())
            self.aux_loss = self.fuse.penalty_loss
        return a, b, z.to(a.dtype)


class SupervisedGraph(nn.Module):
    auxiliary_weight = 0.0
    def loss(self, opt, sar, target):
        logits = self(opt, sar)
        loss = F.cross_entropy(logits, target.long(), ignore_index=self.ignore_index)
        if self.auxiliary_logits is not None:
            loss = loss + self.auxiliary_weight * F.cross_entropy(
                self.auxiliary_logits, target.long(), ignore_index=self.ignore_index)
        return loss + self.aux_loss

    def inputs(self, opt, sar):
        if opt.shape[1] != 3 or sar.shape[1] not in (1, 3):
            raise ValueError('Native image adapter requires optical RGB and SAR 1 or 3 channels')
        # Repeat SAR is an explicit modality adapter, not original RGB-D data.
        if sar.shape[1] == 1:
            if self.sar_adapter != 'repeat_to_3':
                raise ValueError('Native source requires 3 channels: declare sar_adapter:repeat_to_3 explicitly')
            sar = sar.repeat(1, 3, 1, 1)
        return opt, sar


class NativeCMX(SupervisedGraph):
    """Exact pinned MiT graph + official MLP decoder; original stage shapes/heads."""
    def __init__(self, cfg):
        super().__init__()
        from timm.models.layers import DropPath, to_2tuple, trunc_normal_
        source = module_source('cmx')
        encoder = author_classes('cmx/models/encoders/dual_segformer.py', namespace=dict(
            DropPath=DropPath, to_2tuple=to_2tuple, trunc_normal_=trunc_normal_,
            FFM=source.FeatureFusionModule, FRM=source.FeatureRectifyModule))
        name = cfg.get('backbone', 'mit_b2')
        if name not in ('mit_b0', 'mit_b2', 'mit_b4', 'mit_b5'):
            raise ValueError('Only verified official builder variants b0/b2/b4/b5 are enabled')
        if cfg.get('decoder', 'MLPDecoder') != 'MLPDecoder':
            raise ValueError('This native bridge verifies MLPDecoder only; no decoder fallback')
        self.backbone = getattr(encoder, name)()
        channels = (32, 64, 160, 256) if name == 'mit_b0' else (64, 128, 320, 512)
        decoder = author_classes('cmx/models/decoders/MLPDecoder.py')
        self.head = decoder.DecoderHead(in_channels=channels, num_classes=cfg['classes'],
                                       embed_dim=cfg.get('decoder_embed_dim', 512))
        # Match official builder init_weight for the decoder (parameters + BN).
        init = author_classes('cmx/utils/init_func.py')
        init.init_weight(self.head, nn.init.kaiming_normal_, nn.BatchNorm2d,
                         cfg.get('bn_eps', 1e-3), cfg.get('bn_momentum', .1),
                         mode='fan_in', nonlinearity='relu')
        pretrained = cfg.get('pretrained_checkpoint')
        if cfg.get('pretrained', True) and not pretrained:
            raise ValueError('Native CMX requires pretrained_checkpoint or explicit pretrained:false for diagnostics')
        if pretrained:
            self.backbone.init_weights(str(pretrained))
        self.ignore_index = cfg.get('ignore_index', 255)
        self.sar_adapter = cfg.get('sar_adapter', 'none')
        self.auxiliary_logits = None
        self.protocol = dict(variant='native', source_graph='CMX MiT + official MLPDecoder',
                             sar_adapter=self.sar_adapter, heads=[1, 2, 5, 8],
                             channels=list(channels), pretrained=bool(pretrained))

    def forward(self, opt, sar):
        opt, sar = self.inputs(opt, sar)
        self.aux_loss = opt.new_zeros(())
        self.auxiliary_logits = None
        return F.interpolate(self.head(self.backbone(opt, sar)), size=opt.shape[-2:],
                             mode='bilinear', align_corners=False)


class NativeSAGate(SupervisedGraph):
    auxiliary_weight = .2
    def __init__(self, cfg):
        super().__init__()
        source = module_source('sa_gate')
        config = SimpleNamespace(bn_eps=1e-5, bn_momentum=.1)
        enc = author_classes('sa_gate/model/SA-Gate.nyu/dual_resnet.py',
                             namespace=dict(config=config, SAGate=source.SAGate))
        net = author_classes('sa_gate/model/SA-Gate.nyu/network.py',
                             namespace=dict(config=config, resnet101=enc.resnet101))
        pretrained = cfg.get('pretrained_checkpoint')
        if cfg.get('pretrained', True) and not pretrained:
            raise ValueError('Native SA-Gate requires pretrained_checkpoint or explicit pretrained:false for diagnostics')
        self.native = net.DeepLab(cfg['classes'], criterion=None, norm_layer=nn.BatchNorm2d,
                                 pretrained_model=str(pretrained) if pretrained else None)
        # Original train.py initializes business_layer (head) after construction.
        # The absent 2.5D operator types are not used by SA-Gate's DeepLab head;
        # empty isinstance tuples preserve those unreachable branches as false.
        init = author_classes('sa_gate/furnace/utils/init_func.py',
                              namespace=dict(Conv2_5D_Depth=(), Malleable_Conv2_5D_Depth=()))
        init.init_weight(self.native.business_layer, nn.init.kaiming_normal_, nn.BatchNorm2d,
                         config.bn_eps, config.bn_momentum, mode='fan_in', nonlinearity='relu')
        self.ignore_index = cfg.get('ignore_index', 255)
        self.sar_adapter = cfg.get('sar_adapter', 'none')
        self.auxiliary_logits = None
        self.protocol = dict(variant='native', source_graph='SA-Gate NYU ResNet101 + dilated DeepLab',
                             sar_adapter=self.sar_adapter, auxiliary_weight=.2,
                             readout='merge0 and merge3; aux merge3', pretrained=bool(pretrained))

    def forward(self, opt, sar):
        opt, sar = self.inputs(opt, sar)
        self.aux_loss = opt.new_zeros(())
        _, merges = self.native.backbone(opt, sar)
        pred, aux = self.native.head(merges)
        self.auxiliary_logits = F.interpolate(aux, size=opt.shape[-2:], mode='bilinear', align_corners=True)
        return F.interpolate(pred, size=opt.shape[-2:], mode='bilinear', align_corners=True)


class ControlledR18(SupervisedGraph):
    """Explicit adaptation. Never registered under native or strict original claims.

    ASANet is blocked: SFM->stage output norm->CFM and normalized feedback are
    tied to ConvNeXt; silently omitting those norms would violate the M contract.
    SA-Gate FPN all-readout is an explicit task-head adaptation.
    """
    def __init__(self, method, cfg):
        super().__init__()
        if method == 'asanet':
            raise ValueError('ASANet R18 adapter not approved: original ConvNeXt output norm/feedback must be retained')
        from rsbench.model import Encoder, FPNHead
        seed = cfg.get('init_seed', 2026)
        self.opt_encoder = Encoder(cfg.get('opt_channels', 3), cfg.get('pretrained', True), seed)
        self.sar_encoder = Encoder(cfg.get('sar_channels', 1), cfg.get('pretrained', True), seed + 1)
        heads = cfg.get('heads', [1, 2, 4, 8])
        if len(heads) != 4:
            raise ValueError('Four explicit heads required')
        self.stages = nn.ModuleList([AuthorStage(method, c, heads[i]) for i, c in enumerate((64, 128, 256, 512))])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2)
            self.head = FPNHead(cfg['classes'])
        self.method = method
        self.feedback = cfg.get('feedback', method != 'pad')
        if method == 'pad' and self.feedback:
            raise ValueError('PAD has no encoder feedback in original graph')
        self.ignore_index = cfg.get('ignore_index', 255)
        self.auxiliary_logits = None
        self.protocol = dict(variant='controlled_r18', strict_original=False, feedback=self.feedback,
                             channels=[64, 128, 256, 512], heads=heads if method == 'cmx' else None,
                             changes=['ResNet18 encoder', 'all four readouts to FPN64',
                                      'CMX head3 5->4 for C256' if method == 'cmx' else 'common task head'])

    def forward(self, opt, sar):
        self.aux_loss = opt.new_zeros(())
        self.auxiliary_logits = None
        a, b = self.opt_encoder.stem(opt), self.sar_encoder.stem(sar)
        out = []
        for sa, sb, fusion in zip(self.opt_encoder.stages, self.sar_encoder.stages, self.stages):
            a, b = sa(a), sb(b)
            aa, bb, z = fusion(a, b)
            out.append(z)
            self.aux_loss = self.aux_loss + fusion.aux_loss
            if self.feedback:
                a, b = aa, bb
        return self.head(out, opt.shape[-2:])


def build(method, cfg):
    method = method.lower().replace('-', '_')
    if method not in ('cmx', 'asanet', 'sa_gate', 'pad'):
        raise ValueError('Unknown audited interaction method: ' + method)
    variant = cfg.get('variant', 'native')
    if variant == 'controlled_r18':
        return ControlledR18(method, cfg)
    if variant != 'native':
        raise ValueError('Explicit variant must be native or controlled_r18')
    if method == 'cmx':
        return NativeCMX(cfg)
    if method == 'sa_gate':
        return NativeSAGate(cfg)
    raise RuntimeError(method + ' native graph is pinned but BLOCKED: mmsegmentation and '
                       'mmpretrain unavailable/unverified in current venv; install isolated official '
                       'environment and validate full ConvNeXtV2/UPerHead/FCN auxiliary graph. '
                       'No R18 or module-only fallback is allowed.')


def preflight(method, cfg):
    blockers=[]
    records=json.loads((SOURCES/'source_manifest.json').read_text())
    relevant={k:v for k,v in records.items() if k.startswith(method+'/')}
    for key in relevant:checked_source(key)
    if method in ('asanet','pad') and cfg.get('variant','native')=='native':
        blockers.append('Pinned native graph requires isolated mmsegmentation+mmpretrain integration, unavailable/unverified; no approximate fallback')
    if cfg.get('variant','native')=='native' and cfg.get('pretrained',True) and not cfg.get('pretrained_checkpoint'):
        blockers.append('Missing native pretrained_checkpoint; pretrained:false is diagnostic scratch graph only')
    if cfg.get('pretrained_checkpoint') and not Path(cfg['pretrained_checkpoint']).is_file():
        blockers.append('Native pretrained checkpoint path does not exist')
    if cfg.get('variant','native')=='controlled_r18' and method=='asanet':
        blockers.append('R18 adaptation loses required ConvNeXt output norms; adapter not approved')
    return dict(blockers=blockers,source_identity=relevant,
                scope='pinned author graph, modality adapter and training recipe must be declared separately')
