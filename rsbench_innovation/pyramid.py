"""CMFNet and FTransUNet innovative fusion only, before the common FPN64.

No native decoder, prediction layer or ordinary auxiliary head is instantiated.
All host residual blocks, convolutions, strides and BN remain unchanged.
"""
import ast
import copy
import types

import torch
from torch import nn
from torch.nn import functional as F

from rsbench_m.pyramid import cmf_source, ftrans_source, _source, _module

WIDTHS = (64, 128, 256, 512)


def _options(options):
    options = dict(options or {})
    unknown = set(options) - {'image_size'}
    if unknown:
        raise ValueError('Unknown innovation pyramid options: ' + ','.join(sorted(unknown)))
    value = options.get('image_size', 256)
    if isinstance(value, bool) or not isinstance(value, int) or value < 64 or value % 32:
        raise ValueError('image_size must be an integer >=64 divisible by32')
    return value


def _validate(encoders, optical, sar, image_size):
    if optical.ndim != 4 or sar.ndim != 4 or (optical.shape[1], sar.shape[1]) != (3, 1):
        raise ValueError('Innovation adapter requires RGB3/SAR1 BCHW')
    if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != (image_size, image_size) or sar.shape[-2:] != optical.shape[-2:]:
        raise ValueError('Input must match explicitly registered square image_size')
    if getattr(encoders, 'name', None) != 'resnet18':
        raise ValueError('Innovation adapter requires standard dual ResNet18')


def _host_features(host, x):
    x = host.stem(x)
    features = []
    for stage in host.stages:
        x = stage(x)
        features.append(x)
    return features




def _paper_attention_node():
    """Paper CMTrans Eqs3/4: each query reads the OTHER modality value.

    Eq1/2 and the paragraph preceding Eq3 explicitly share K/V weights across
    heads; source key[0]/value[0] reuse is retained (not treated as an error).
    """
    tree = ast.parse(_source('ssrs', 'CMFNet/Utils/CMFNet.py'))
    source_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Attention_org_cross')
    node = copy.deepcopy(next(n for n in source_class.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    count = 0
    for part in ast.walk(node):
        if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute):
            if isinstance(part.func.value, ast.Name) and part.func.value.id == 'torch' and part.func.attr == 'matmul':
                if len(part.args) == 2 and isinstance(part.args[1], ast.Name) and part.args[1].id in {'multi_head_V', 'multi_head_Vd'}:
                    part.args[1].id = {'multi_head_V':'multi_head_Vd', 'multi_head_Vd':'multi_head_V'}[part.args[1].id]
                    count += 1
    if count != 8:
        raise RuntimeError('Expected exactly eight CMTrans value operands in locked author source')
    return node


def _paper_attention(instance):
    original = type(instance).forward
    node = _paper_attention_node()
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 '<cmf-paper-equations3-4-opposite-value>', 'exec'), namespace)
    instance.forward = types.MethodType(namespace['forward'], instance)


def _sliced_method(instance, source_function, terminal_kind):
    """Dependency slice: remove only discarded auxiliary terminal computations.

    Every retained expression is an unchanged source AST node. Output slots5-8
    become None because the published CMF forward never consumes those slots.
    """
    source_tree = ast.parse(_source('ssrs', 'CMFNet/Utils/CMFNet.py'))
    source_class = next(n for n in source_tree.body if isinstance(n, ast.ClassDef) and n.name == type(instance).__name__)
    node = copy.deepcopy(next(n for n in source_class.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    if terminal_kind == 'attention':
        node = _paper_attention_node()
    node.decorator_list = []
    for part in ast.walk(node):
        if isinstance(part, ast.Return) and isinstance(part.value, ast.Tuple):
            if len(part.value.elts) != 9:
                raise RuntimeError('Unrecognized CMF terminal return')
            part.value.elts[4:8] = [ast.Constant(None) for _ in range(4)]
        if terminal_kind == 'block' and isinstance(part, ast.Call):
            if isinstance(part.func, ast.Attribute) and part.func.attr == 'channel_attn':
                if len(part.args) != 10:
                    raise RuntimeError('Unrecognized CMF channel attention call')
                part.args[4] = ast.Constant(None)  # terminal paper optical path never reads optical K/V
                part.args[5:9] = [ast.Constant(None) for _ in range(4)]
    def names(tree, context):
        return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, context)}
    result = node.body[-1]
    if not isinstance(result, ast.Return):
        raise RuntimeError('CMF forward must end with explicit return')
    needed = names(result, ast.Load)
    retained = [result]
    for statement in reversed(node.body[:-1]):
        assigned = names(statement, ast.Store)
        mutation = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and isinstance(n.func.value, ast.Name) and n.func.value.id in needed
                       and n.func.attr in {'append', 'extend'} for n in ast.walk(statement))
        # Retain the original for-loop building embcat/embcatd. Its dynamic
        # locals()[name] references cannot be conservatively unrolled.
        loop = isinstance(statement, ast.For)
        if assigned & needed or mutation or loop:
            retained.append(statement)
            needed -= assigned
            needed |= names(statement, ast.Load)
    node.body = list(reversed(retained))
    namespace = dict(source_function.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 '<cmf-discarded-output-source-slice>', 'exec'), namespace)
    instance.forward = types.MethodType(namespace[node.name], instance)
    used_attributes = {n.attr for n in ast.walk(node)
                       if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'self'}
    removed = []
    for name in list(instance._modules):
        if name not in used_attributes:
            removed.append(name)
            delattr(instance, name)
    return removed


def _prune_unused_cmf(cross, multiscale):
    """Drop source key/value heads never indexed, and unused terminal aux path."""
    before = {name: p.numel() for name, p in cross.named_parameters()}
    before.update({'multiscale.' + name: p.numel() for name, p in multiscale.named_parameters()})
    # The paper explicitly shares K/V weights across heads, matching source index0.
    # Indices1-3 never execute; retaining them would inflate parameter counts.
    for transformer in (cross, multiscale):
        for block in transformer.encoder.layer:
            attention = block.channel_attn
            for name in ('key', 'value', 'keyd', 'valued'):
                if hasattr(attention, name):
                    layers = getattr(attention, name)
                    if len(layers) != 4:
                        raise RuntimeError('Unexpected CMF source head declaration')
                    setattr(attention, name, nn.ModuleList([layers[0]]))
    for block in cross.encoder.layer:
        _paper_attention(block.channel_attn)
    final = cross.encoder.layer[-1]
    attention = final.channel_attn
    # Attention source returns O1..O4,Od1..Od4,weights; terminal auxiliary
    # outputs feed neither MCATrans nor any host/FPN feature.
    _sliced_method(attention, type(attention).forward, 'attention')
    _sliced_method(final, type(final).forward, 'block')
    _sliced_method(cross.encoder, type(cross.encoder).forward, 'encoder')
    _sliced_method(cross, type(cross).forward, 'cross')
    after = {name: p.numel() for name, p in cross.named_parameters()}
    after.update({'multiscale.' + name: p.numel() for name, p in multiscale.named_parameters()})
    return {'removed_parameter_names': sorted(set(before) - set(after)),
            'removed_parameter_count': sum(before[name] for name in set(before) - set(after)),
            'rule': 'only published-forward unreachable keys and discarded final auxiliary outputs; retained arithmetic is unchanged source AST',
            'train_stochastic_boundary': 'discarded auxiliary dropout calls removed; distribution preserved but same global RNG seed need not yield identical later dropout masks'}


class CombinedSqueezeExcitation(nn.Module):
    """CMFNet Eq.8: two independent GAP -> C-to-C 1x1 -> sigmoid gates.

    Use the pinned author's attention factory without constructing VGG/SegNet.
    No bottleneck reduction is introduced.
    """
    def __init__(self, channels=512):
        super().__init__()
        native = cmf_source()
        self.channels = channels
        self.opt_gate = native.CMFNet.attention(None, channels)
        self.sar_gate = native.CMFNet.attention(None, channels)

    def forward(self, optical, sar):
        if optical.shape != sar.shape or optical.ndim != 4 or optical.shape[1] != self.channels:
            raise ValueError('CSE requires aligned BCHW features at its declared width')
        return optical * self.opt_gate(optical) + sar * self.sar_gate(sar)


class CMFInnovation(nn.Module):
    """Author CMTrans + MCATrans + enhanced residual skips; standard host pyramid.

    The four native VGG skip scales start at stride1; here the four *actual*
    ResNet18 outputs start at stride4. Attention dimensions remain64/128/256/512.
    """
    def __init__(self, classes, options=None):
        super().__init__()
        self.image_size = _options(options)
        # Recheck locked bytes even if the isolated module has been cached.
        _source('ssrs', 'CMFNet/Utils/CMFNet.py')
        _source('ssrs', 'CMFNet/Config.py')
        native = cmf_source()
        config = native.config.get_CTranS_config()
        self.cross = native.ChannelTransformer_cross(
            config, False, self.image_size // 4, list(WIDTHS), [8, 4, 2, 1])
        self.self_attention = native.ChannelTransformer(
            config, False, self.image_size // 4, list(WIDTHS), [8, 4, 2, 1])
        pruned = _prune_unused_cmf(self.cross, self.self_attention)
        # A parameter-free fifth logical scale preserves all four transformer
        # readouts. Its CSE output supplies the deepest FPN readout as context.
        # It is an explicit bridge, not the original fifth VGG convolution stage.
        self.top_pool = nn.MaxPool2d(2)
        self.cse = CombinedSqueezeExcitation(WIDTHS[-1])
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
        self.regularizers = {}
        self.metadata = {
            'method': 'CMFNet-paper-oppositeV-CSE-hostwidth-R18-FPN64-V2',
            'source': 'SHA-checked ssrs/CMFNet/Utils/CMFNet.py and Config.py',
            'paper': 'https://doi.org/10.1109/JSTARS.2022.3165005',
            'preserved': [
                'four native CMTrans blocks and four native MCATrans blocks',
                'paper four-head channel attention with shared K/V, separate Q per head, normalization, FFN and residual operations',
                'native learned embedding and token-to-feature reconstruction',
                'raw optical plus enhanced multiscale residual skips before common FPN64',
                'fifth logical scale CSE: independent per-modality GAP/1x1/sigmoid gates and weighted sum'],
            'excluded_noninnovative': [
                'VGG16 encoders and SegNet ordinary convolutional decoder',
                'max unpool decoder and ordinary native classification convolution',
                'fifth VGG convolution stage; its CSE fusion is retained'],
            'adaptations': [
                'native full-resolution/stride2/4/8 skip grid mapped to actual R18 stride4/8/16/32 outputs',
                'adapted patches8/4/2/1 replace native16/8/4/2; common token grid H/32 rather than native H/16',
                'author raw+enhanced residual skip injected into common FPN64 instead of native decoder',
                'maxpool2 on both C4 maps creates a logical fifth scale at stride64, width512',
                'CSE context bilinearly restored to C4 and added to its raw+enhanced readout',
                'logical fifth scale omits original VGG5 convolutions; not native geometry equivalence'],
            'added_interfaces': ['no channel projections: fusion widths match host64/128/256/512',
                                 'parameter-free maxpool2 fifth-scale bridge and bilinear CSE-to-C4 context'],
            'feedback': 'none; author fusion is pyramid readout and does not modify continuing encoders',
            'unused_source_pruning': pruned,
            'source_version_boundary': [
                'paper Eqs3/4 selected: RGB attention reads SAR value and SAR attention reads RGB value; exact eight source matmul V operands swapped; released own-V behavior is not used',
                'paper explicitly shares K/V weights across heads; retain source index0 sharing and remove unreachable index1-3 declarations; prune unconsumed terminal auxiliary path'],
            'full_native_equivalence': False,
            'image_size': self.image_size,
            'token_grid': self.image_size // 32,
            'common_head': 'external unchanged rsbench.model.FPNHead width64',
            'fusion_interface_widths': list(WIDTHS),
            'cse': {'channels':512, 'input_stride':64, 'readout_stride':32,
                    'formula':'opt*sigmoid(conv_opt(GAP(opt))) + sar*sigmoid(conv_sar(GAP(sar)))',
                    'bridge':'pool C4 -> CSE -> bilinear to C4 -> add deepest readout'},
        }

    def forward_features(self, encoders, optical, sar):
        _validate(encoders, optical, sar, self.image_size)
        self.regularizers = {}
        left = _host_features(encoders.opt, optical)
        right = _host_features(encoders.sar, sar)
        cross = self.cross(*left, *right)
        enhanced = self.self_attention(*cross[:4])[:4]
        # Author reconstruction includes its own residuals; this is the further
        # raw-optical skip sum used at each ordinary decoder skip in the source.
        result = [raw + fused for raw, fused in zip(left, enhanced)]
        context = self.cse(self.top_pool(left[-1]), self.top_pool(right[-1]))
        result[-1] = result[-1] + F.interpolate(
            context, size=result[-1].shape[-2:], mode='bilinear', align_corners=False)
        return result


class FTransInnovation(nn.Module):
    """Author shallow fusion and full fusion-ViT; no DecoderCup/prediction layers."""
    def __init__(self, classes, options=None):
        super().__init__()
        self.image_size = _options(options)
        _source('ssrs', 'FTransUNet/model/vitcross_seg_modeling.py')
        _source('ssrs', 'FTransUNet/model/vit_seg_configs.py')
        res_source = _source('ssrs', 'FTransUNet/model/vit_seg_modeling_resnet_skip.py')
        native = ftrans_source()
        res = _module('ftrans_resnet', res_source)
        self.sff = nn.ModuleList(res.SqueezeAndExciteFusionAdd(c) for c in (64, 64, 128, 512))
        conf = copy.deepcopy(native.CONFIGS['R50-ViT-B_16'])
        self.encoder = native.Encoder(conf, False)
        self.patch_embeddings = nn.Conv2d(WIDTHS[-1], 768, 1)
        self.patch_embeddingsd = nn.Conv2d(WIDTHS[-1], 768, 1)
        grid = self.image_size // 16
        self.position_embeddings = nn.Parameter(torch.zeros(1, grid * grid, 768))
        self.dropout = nn.Dropout(conf.transformer.dropout_rate)
        self.output_project = nn.ModuleList([nn.Conv2d(768, 256, 1), nn.Conv2d(768, 512, 1)])
        self.regularizers = {}
        self.metadata = {
            'method': 'FTransUNet-innovation-only-R18-FPN64',
            'source': 'SHA-checked ssrs/FTransUNet/model author classes',
            'paper': 'https://doi.org/10.1109/TGRS.2024.3373033',
            'preserved': [
                'four SFF shallow fusion stages with optical-only feedback',
                'full native fusion-ViT three SA, six MBA and three SA blocks',
                'native hidden768, twelve heads, MLP3072, dual-stream LN/FFN/residual',
                'four independent MBA scalar mixing weights initialized0.5, not softmax',
                'shared learned positions and terminal dual-stream token sum'],
            'excluded_noninnovative': [
                'original hybrid R50v2 encoder',
                'DecoderCup, ordinary upsampling/skip convolutions and segmentation head',
                'ordinary auxiliary classification heads'],
            'adaptations': [
                'SFF at prepool stem,C1,C2 and C4; standard C3 and C4 form final logical CNN block',
                'SFF widths64/64/128/512 replace original64/256/512/1024',
                'C4 OS32 bilinear resized to OS16 before fusion-ViT; cannot restore missing spatial detail',
                'fused C1 and C2 provide unchanged64/128 shallow readouts',
                'deep token sum explicitly reshaped to OS16, projected768->256 for C3 readout',
                'deep token sum resized to OS32, projected768->512 for C4 readout',
                'original stride2 shallow skip continues through optical feedback; no separate stride2 FPN input'],
            'added_interfaces': [
                'direct host512->internal768 token embeddings; no intermediate1024 expansion',
                'OS32-to-OS16 and OS16-to-OS32 bilinear align_corners=False bridges',
                'two deep output projections768->256 and768->512'],
            'feedback': 'SFF sum enters optical continuation only; SAR stays own stream',
            'fusion_pretraining': 'scratch; no extra VFM or original R50 checkpoint loaded',
            'incompatibilities': [
                'standard R18v1 BN differs from original R50v2 GN and original encoder output stride',
                'deep tensor reconstruction is a documented common-head adaptation, not native DecoderCup equivalence',
                'RGB/SAR replaces original RGB/DSM; no sensor-equivalence claim'],
            'full_native_equivalence': False,
            'image_size': self.image_size,
            'token_grid': grid,
            'fusion_interface_widths': list(WIDTHS),
            'common_head': 'external unchanged rsbench.model.FPNHead width64',
        }

    @staticmethod
    def _prepool(host, x):
        return host.stem[2](host.stem[1](host.stem[0](x)))

    def forward_features(self, encoders, optical, sar):
        _validate(encoders, optical, sar, self.image_size)
        self.regularizers = {}
        left, right = encoders.opt, encoders.sar
        a, b = self._prepool(left, optical), self._prepool(right, sar)
        a = self.sff[0](a, b)
        a, b = left.stem[3](a), right.stem[3](b)
        shallow = []
        for stage in (0, 1):
            a, b = left.stages[stage](a), right.stages[stage](b)
            a = self.sff[stage + 1](a, b)
            shallow.append(a)
        for stage in (2, 3):
            a, b = left.stages[stage](a), right.stages[stage](b)
        a = self.sff[3](a, b)
        size = (self.image_size // 16,) * 2
        a = F.interpolate(a, size=size, mode='bilinear', align_corners=False)
        b = F.interpolate(b, size=size, mode='bilinear', align_corners=False)
        x = self.dropout(self.patch_embeddings(a).flatten(2).transpose(1, 2) + self.position_embeddings)
        y = self.dropout(self.patch_embeddingsd(b).flatten(2).transpose(1, 2) + self.position_embeddings)
        x, y, _ = self.encoder(x, y)
        grid = self.image_size // 16
        deep = (x + y).transpose(1, 2).reshape(x.shape[0], 768, grid, grid)
        coarse = F.interpolate(deep, size=(self.image_size // 32,) * 2,
                               mode='bilinear', align_corners=False)
        return [*shallow, self.output_project[0](deep), self.output_project[1](coarse)]






