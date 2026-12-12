"""Fixed hosts, explicit joint block execution and auditable QKV insertion."""
import ast
import copy
import hashlib
import inspect
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, swin_t
from torchvision.models.swin_transformer import shifted_window_attention


WIDTHS = {'swin_t': (96, 192, 384, 768), 'resnet18': (64, 128, 256, 512)}


def state_hash(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checked_weights(record):
    if not isinstance(record, dict) or not record.get('path') or not record.get('sha256'):
        raise ValueError('Pretrained backbone requires path and full SHA256; no random fallback')
    path = Path(record['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Backbone checkpoint missing or SHA256 mismatch')
    return torch.load(path, map_location='cpu', weights_only=True)


def bhwc(x): return x.permute(0, 2, 3, 1).contiguous()
def bchw(x): return x.permute(0, 3, 1, 2).contiguous()


def _compile_delta_attention():
    """Keep the installed author's entire attention, insert one QKV delta only."""
    source = inspect.getsource(shifted_window_attention)
    node = ast.parse(source).body[0]
    node.name = '_attention_delta'
    node.decorator_list = []
    node.args.kwonlyargs.append(ast.arg(arg='extra_qkv'))
    node.args.kw_defaults.append(None)
    found = 0
    body = []
    for item in node.body:
        body.append(item)
        if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'qkv' for t in item.targets):
            if isinstance(item.value, ast.Call) and isinstance(item.value.func, ast.Attribute) and item.value.func.attr == 'linear':
                body.extend(ast.parse('qkv = qkv + extra_qkv').body)
                found += 1
    if found != 1:
        raise RuntimeError('Unrecognized torchvision QKV source; adapter refuses a guessed rewrite')
    node.body = body
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = dict(shifted_window_attention.__globals__)
    exec(compile(tree, '<checked-torchvision-qkv-insertion>', 'exec'), namespace)
    return namespace['_attention_delta'], hashlib.sha256(source.encode()).hexdigest()


_DELTA_ATTENTION, ATTENTION_SOURCE_SHA256 = _compile_delta_attention()


def attention_with_delta(attention, x, delta):
    if delta is None:
        return attention(x)
    if delta.shape != (*x.shape[:-1], 3 * x.shape[-1]):
        raise ValueError('QKV delta must be BHWC with exactly 3C channels')
    batch, height, width, channels = x.shape
    wh, ww = attention.window_size
    padded_h = height + (wh - height % wh) % wh
    padded_w = width + (ww - width % ww) % ww
    shift = list(attention.shift_size)
    if wh >= padded_h: shift[0] = 0
    if ww >= padded_w: shift[1] = 0
    delta = F.pad(delta, (0, 0, 0, padded_w - width, 0, padded_h - height))
    if sum(shift): delta = torch.roll(delta, shifts=(-shift[0], -shift[1]), dims=(1, 2))
    delta = delta.view(batch, padded_h // wh, wh, padded_w // ww, ww, 3 * channels)
    delta = delta.permute(0, 1, 3, 2, 4, 5).reshape(-1, wh * ww, 3 * channels)
    return _DELTA_ATTENTION(x, attention.qkv.weight, attention.proj.weight,
        attention.get_relative_position_bias(), attention.window_size, attention.num_heads,
        shift_size=attention.shift_size, attention_dropout=attention.attention_dropout,
        dropout=attention.dropout, qkv_bias=attention.qkv.bias, proj_bias=attention.proj.bias,
        training=attention.training, extra_qkv=delta)


class HostEncoder(nn.Module):
    def __init__(self, name, channels, seed, pretrained=None, diagnostic=False):
        super().__init__()
        if name not in WIDTHS: raise ValueError('Supported fixed hosts: swin_t, resnet18')
        if channels not in (1, 3): raise ValueError('Host input must be RGB3 or SAR1')
        if pretrained is None and not diagnostic:
            raise ValueError('Random backbone is allowed only in diagnostic mode')
        self.name = name
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            net = (swin_t if name == 'swin_t' else resnet18)(weights=None)
            if pretrained is not None: net.load_state_dict(checked_weights(pretrained), strict=True)
            if name == 'swin_t':
                if channels == 1:
                    old = net.features[0][0]
                    conv = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride,
                                     old.padding, bias=old.bias is not None)
                    with torch.no_grad():
                        conv.weight.copy_(old.weight.sum(1, keepdim=True))
                        if old.bias is not None: conv.bias.copy_(old.bias)
                    net.features[0][0] = conv
                self.stem = net.features[0]
                self.stages = nn.ModuleList([net.features[i] for i in (1, 3, 5, 7)])
                self.downsamples = nn.ModuleList([net.features[i] for i in (2, 4, 6)])
            else:
                if channels == 1:
                    conv = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
                    with torch.no_grad(): conv.weight.copy_(net.conv1.weight.sum(1, keepdim=True))
                    net.conv1 = conv
                self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
                self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
                self.downsamples = nn.ModuleList()


def _pair_call(schedule, name, args, a, b):
    callback = getattr(schedule, name, None)
    return (a, b) if callback is None else callback(*args, a, b)


class EncoderPair(nn.Module):
    def __init__(self, name, seed=2026, pretrained=None, diagnostic=False):
        super().__init__()
        self.name = name
        self.widths = WIDTHS[name]
        self.opt = HostEncoder(name, 3, seed, pretrained, diagnostic)
        self.sar = HostEncoder(name, 1, seed, pretrained, diagnostic)
        self.initial_hashes = {'opt': state_hash(self.opt), 'sar': state_hash(self.sar)}

    def _block(self, schedule, stage, local, index, a, b):
        left, right = self.opt.stages[stage][local], self.sar.stages[stage][local]
        an, bn = left.norm1(a), right.norm1(b)
        delta = getattr(schedule, 'qkv_delta', None)
        pair = None if delta is None else delta(stage, local, index, an, bn)
        da, db = (None, None) if pair is None else pair
        ax, by = attention_with_delta(left.attn, an, da), attention_with_delta(right.attn, bn, db)
        ax, by = _pair_call(schedule, 'attention_output', (stage, local, index), bchw(ax), bchw(by))
        a, b = a + left.stochastic_depth(bhwc(ax)), b + right.stochastic_depth(bhwc(by))
        ax, by = _pair_call(schedule, 'after_attention', (stage, local, index), bchw(a), bchw(b))
        a, b = bhwc(ax), bhwc(by)
        an, bn = left.norm2(a), right.norm2(b)
        mlp_pair = getattr(schedule, 'mlp_pair', None)
        ax, by = (left.mlp(an), right.mlp(bn)) if mlp_pair is None else mlp_pair(stage, local, index, an, bn, left.mlp, right.mlp)
        a, b = a + left.stochastic_depth(ax), b + right.stochastic_depth(by)
        ax, by = _pair_call(schedule, 'after_mlp', (stage, local, index), bchw(a), bchw(b))
        return bhwc(ax), bhwc(by)

    def forward(self, optical, sar, schedule, capture=None):
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != sar.shape[-2:]:
            raise ValueError('Unaligned modalities')
        a, b = self.opt.stem(optical), self.sar.stem(sar)
        opt_features, sar_features, readouts = [], [], []
        index = 0
        for stage in range(4):
            if self.name == 'swin_t': a, b = bchw(a), bchw(b)
            a, b = _pair_call(schedule, 'before_stage', (stage,), a, b)
            if self.name == 'swin_t':
                a, b = bhwc(a), bhwc(b)
                for local in range(len(self.opt.stages[stage])):
                    a, b = self._block(schedule, stage, local, index, a, b)
                    index += 1
                a, b = bchw(a), bchw(b)
            else:
                a, b = self.opt.stages[stage](a), self.sar.stages[stage](b)
            a, b, z = schedule.after_stage(stage, a, b)
            opt_features.append(a); sar_features.append(b); readouts.append(z)
            if self.name == 'swin_t':
                a, b = bhwc(a), bhwc(b)
                if stage < 3: a, b = self.opt.downsamples[stage](a), self.sar.downsamples[stage](b)
        if capture is not None: capture(opt_features,sar_features,readouts)
        result = schedule.readout(opt_features, sar_features, readouts)
        if len(result) != 4: raise ValueError('Mechanism must explicitly supply four readouts')
        for level, (value, reference, channels) in enumerate(zip(result, opt_features, self.widths)):
            if value.shape != reference.shape or value.shape[1] != channels:
                raise ValueError(f'Readout {level} shape differs from fixed host: {value.shape} / {reference.shape}')
        return result
