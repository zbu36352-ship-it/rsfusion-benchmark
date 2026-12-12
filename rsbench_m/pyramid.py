"""Pinned complete fusion graphs; native topology, explicit task/initialization contracts.

This module does not replace the existing U-track code. Source transforms below
only isolate author imports and extract notebook definitions; numerical operators
are author code. See third_party_m/pyramid/source_manifest.json.
"""
from pathlib import Path
import ast
import hashlib
import importlib
import json
import sys
import types
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1] / 'third_party_m' / 'pyramid'
DEPENDENCIES = ROOT / 'dependencies'
if str(DEPENDENCIES) not in sys.path:
    sys.path.append(str(DEPENDENCIES))


def _source(repo, path):
    info = json.loads((ROOT / 'source_manifest.json').read_text())[repo]['files'][path]
    payload = (ROOT / repo / path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != info['sha256']:
        raise RuntimeError(f'Pinned source hash mismatch: {repo}/{path}')
    return payload.decode('utf-8-sig')


def _module(name, source):
    full = 'rsbench_m._pyramid_' + name
    if full in sys.modules:
        return sys.modules[full]
    mod = types.ModuleType(full)
    mod.__file__ = str(ROOT / (name + '.py'))
    sys.modules[full] = mod
    try:
        exec(compile(source, mod.__file__, 'exec'), mod.__dict__)
    except Exception:
        del sys.modules[full]
        raise
    return mod


def phf_source():
    fn = _module('phf_function', _source('phfnet', 'models/module/function.py'))
    gru = _module('phf_gru', _source('phfnet', 'models/module/ConvGRU.py'))
    src = _source('phfnet', 'models/PHFNet.py')
    src = src.replace('from models.module.function import adaptive_instance_normalization, calc_mean_std',
                      f'from {fn.__name__} import adaptive_instance_normalization, calc_mean_std')
    src = src.replace('from models.module.ConvGRU import convGRU', f'from {gru.__name__} import convGRU')
    return _module('phf', src)


def cmf_source():
    cfg = _module('cmf_config', _source('ssrs', 'CMFNet/Config.py'))
    src = _source('ssrs', 'CMFNet/Utils/CMFNet.py')
    src = src.replace('import Config as config', f'import {cfg.__name__} as config')
    return _module('cmf', src)


def ftrans_source():
    cfg = _module('ftrans_config', _source('ssrs', 'FTransUNet/model/vit_seg_configs.py'))
    resnet = _module('ftrans_resnet', _source('ssrs', 'FTransUNet/model/vit_seg_modeling_resnet_skip.py'))
    src = _source('ssrs', 'FTransUNet/model/vitcross_seg_modeling.py')
    src = src.replace('import model.vit_seg_configs as configs', f'import {cfg.__name__} as configs')
    src = src.replace('from model.vit_seg_modeling_resnet_skip import FuseResNetV2',
                      f'from {resnet.__name__} import FuseResNetV2')
    # scipy is only used to resize NPZ position embeddings. Forward is unchanged.
    src = src.replace('from scipy import ndimage', '''class _LazyNDImage:
    def __getattr__(self, name):
        from scipy import ndimage
        return getattr(ndimage, name)
ndimage = _LazyNDImage()''')
    return _module('ftrans', src)


def mft_source():
    notebook = json.loads(_source('mft', 'Model/MFT.ipynb'))
    candidates = []
    for i, cell in enumerate(notebook['cells']):
        text = ''.join(cell.get('source', []))
        if 'class MCrossAttention' in text and 'class MFT(' in text:
            candidates.append((i, text))
    if len(candidates) != 1:
        raise RuntimeError('Expected exactly one pinned channel-tokenization MFT notebook cell')
    cell_i, text = candidates[0]
    # Notebook begins with shell installs and includes top-level training. Select
    # the first architecture definitions only, preserving their original AST.
    text = '\n'.join(line for line in text.splitlines() if not line.startswith('!'))
    tree = ast.parse(text)
    names = {'HetConv','MCrossAttention','Mlp','Block','TransformerEncoder','MFT'}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            selected.append(ast.get_source_segment(text, node))
            names.remove(node.name)
    if names:
        raise RuntimeError(f'Missing MFT classes: {names}')
    prelude = 'import copy\nimport torch\nimport torch.nn as nn\nfrom torch.nn import LayerNorm,Linear,Dropout,Softmax\nfrom einops import rearrange\npatchsize=11\n'
    mod = _module('mft', prelude + '\n\n'.join(selected))
    mod.audit_notebook_cell = cell_i
    return mod


class NativeContract(nn.Module):
    def __init__(self, model, method, task, output_kind, channels, image_size=None):
        super().__init__()
        self.model = model
        self.method = method
        self.task = task
        self.output_kind = output_kind
        self.channels = tuple(channels)
        self.image_size = image_size
        self.audit_metadata = dict(method=method, task=task, output_kind=output_kind,
                                   graph='pinned_native_complete', pretrained=False,
                                   claim='source_graph_reproduction_not_published_accuracy')

    def forward(self, optical, auxiliary):
        if optical.ndim != 4 or auxiliary.ndim != 4:
            raise ValueError('Inputs must be BCHW')
        if (optical.shape[1], auxiliary.shape[1]) != self.channels:
            raise ValueError(f'{self.method} expects input channels {self.channels}')
        if optical.shape[0] != auxiliary.shape[0] or optical.shape[2:] != auxiliary.shape[2:]:
            raise ValueError('Paired input batch/spatial shapes must match')
        if self.image_size and optical.shape[2:] != (self.image_size, self.image_size):
            raise ValueError(f'{self.method} pinned input requires {self.image_size}x{self.image_size}')
        if self.method == 'phfnet' and (min(optical.shape[2:]) < 16 or any(s % 8 for s in optical.shape[2:])):
            raise ValueError('PHFNet requires size divisible by 8, >=16 (nondegenerate instance statistics)')
        # CMFNet/FTrans authors expect auxiliary BHW and unsqueeze internally.
        aux = auxiliary[:, 0] if self.method in {'cmfnet', 'ftransunet'} else auxiliary
        return self.model(optical, aux)


def build(method, config):
    method = method.lower().replace('-', '').replace('_', '')
    if method not in {'cmfnet','ftransunet','mft','phfnet'}:
        raise ValueError(f'Unknown pyramid method: {method}')
    channels = tuple(config.get('in_channels', (3, 1)))
    classes = int(config.get('num_classes', 7))
    image_size = int(config.get('image_size', 256))
    pretrained = config.get('pretrained', 'none')
    if method in {'mft','phfnet'} and pretrained not in {None,False,'none',''}:
        raise ValueError(f'{method} author recipe is from scratch; no silently ignored pretrained argument')
    if method in {'cmfnet', 'ftransunet'}:
        if channels != (3, 1):
            raise ValueError(f'{method} author graph requires (3,1) channels; no implicit stem rewrite')
        if image_size != 256:
            raise ValueError(f'{method} current pinned recipe is 256; no implicit position/grid resizing')
        if pretrained in {None, False, 'none', ''} and config.get('initialization') != 'scratch_audit':
            raise ValueError('Author recipe uses pretrained weights. Set explicit pretrained path, or initialization=scratch_audit for an explicitly separate graph smoke test')
    if method == 'cmfnet':
        model = cmf_source().CMFNet(in_channels=3, out_channels=classes)
        if pretrained not in {None, False, 'none', ''}:
            raise ValueError('CMFNet official VGG mapping catches load failures silently; unverified initializer blocked. Use scratch_audit or separately audited full checkpoint.')
        result = NativeContract(model, method, 'dense', 'log_probs', channels, 256)
    elif method == 'ftransunet':
        mod = ftrans_source()
        cfg = mod.CONFIGS['R50-ViT-B_16']
        import copy
        cfg = copy.deepcopy(cfg)
        cfg.n_classes = classes
        cfg.n_skip = 3
        cfg.patches.grid = (16, 16)
        model = mod.VisionTransformer(cfg, img_size=256, num_classes=classes)
        if pretrained not in {None, False, 'none', ''}:
            import numpy as np
            path = Path(pretrained)
            if not path.is_file():
                raise FileNotFoundError(f'FTransUNet author R50+ViT NPZ missing: {path}')
            model.load_from(np.load(path))
        result = NativeContract(model, method, 'dense', 'logits', channels, 256)
        result.audit_metadata['pretrained'] = pretrained not in {None, False, 'none', ''}
    elif method == 'mft':
        if channels[0] < 9:
            raise ValueError('Native MFT requires HSI spectral depth >=9; RGB cannot run its (9,3,3) spectral convolution. Dense RGB adaptation is a different experiment.')
        if image_size != 11:
            raise ValueError('MFT native patch contract is 11x11; no dense broadcasting adaptation')
        model = mft_source().MFT(16, channels[0], channels[1], classes, False)
        result = NativeContract(model, method, 'patch_classification', 'logits', channels, 11)
    else:
        model = phf_source().PHFNet(channels[0], channels[1], classes)
        # Author training script reinitializes Conv2d/Linear weights after construction.
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
        result = NativeContract(model, method, 'dense', 'logits', channels)
        result.audit_metadata['loss'] = 'cross_entropy; author sparse supervision ignore_index=-1; common dense protocol must explicitly map labels'
        result.audit_metadata['initialization'] = 'author_train_script_xavier_uniform_conv_linear'
    return result


def preflight(method, config):
    """Validate contracts and content identities without allocating a model."""
    method = method.lower().replace('-', '').replace('_', '')
    blockers = []
    channels = tuple(config.get('in_channels', (3,1)))
    size = int(config.get('image_size',256))
    pretrained = config.get('pretrained','none')
    if method in {'mft','phfnet'} and pretrained not in {None,False,'none',''}:
        blockers.append('Author recipe is from scratch; supplied pretrained argument is unsupported')
    if method in {'cmfnet','ftransunet'}:
        if channels != (3,1) or size != 256:
            blockers.append('Pinned author dense recipe requires channels=(3,1), image_size=256')
        if pretrained in {None,False,'none',''} and config.get('initialization') != 'scratch_audit':
            blockers.append('Missing author pretrained weights; scratch_audit only permits an explicit structural check')
        if pretrained not in {None,False,'none',''}:
            if method == 'cmfnet':
                blockers.append('Author VGG partial mapping/swallowed load failure requires separate audited initializer')
            elif not Path(pretrained).is_file():
                blockers.append('FTransUNet author R50+ViT NPZ path does not exist')
    if method == 'mft' and (channels[0] < 9 or size != 11):
        blockers.append('Native MFT requires spectral HSI >=9 bands and 11x11 patch classification; RGB dense adaptation forbidden')
    manifest = json.loads((ROOT/'source_manifest.json').read_text())
    repos = ['ssrs'] if method in {'cmfnet','ftransunet'} else ['mft' if method=='mft' else 'phfnet']
    identities = {}
    for repo in repos:
        rec = manifest[repo]
        for path in rec['files']:
            _source(repo,path)
        identities[repo] = dict(repository=rec['repository'],commit=rec['commit'],
                                files={p:r['sha256'] for p,r in rec['files'].items()})
    return {'blockers':blockers,'source_identity':identities,
            'scope':'native source graph; model initialization and dataset task are explicit separate contracts'}
