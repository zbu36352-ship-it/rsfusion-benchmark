"""Execute selected, unchanged AST bodies from commit/SHA256-pinned authors.

The extraction excludes full-network imports (MMSeg/GRU) that these fusion
classes do not use. No class/function algorithm is rewritten or substituted.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def checked_nodes(name, symbols, namespace=None):
    path = ROOT / 'third_party' / (name + '.py')
    record = json.loads((ROOT/'third_party/source_manifest.json').read_text())[name]
    if not record.get('commit') or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise RuntimeError('Unpinned or modified author source: ' + name)
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in symbols]
    if {n.name for n in nodes} != set(symbols):
        raise RuntimeError('Author symbols changed: ' + name)
    env = dict(torch=torch, nn=nn, F=F)
    env.update(namespace or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
    return SimpleNamespace(**env)


def esanet_se(channels):
    se = checked_nodes('esanet_utils', ['SqueezeAndExcitation'])
    fusion = checked_nodes('esanet_fusion', ['SqueezeAndExciteFusionAdd'],
                           {'SqueezeAndExcitation': se.SqueezeAndExcitation})
    return fusion.SqueezeAndExciteFusionAdd(channels)


def phfnet_amf(channels):
    functions = checked_nodes('phfnet_functions', ['calc_mean_std', 'adaptive_instance_normalization'])
    fusion = checked_nodes('phfnet', ['NormInteraction'], {
        'calc_mean_std': functions.calc_mean_std,
        'adaptive_instance_normalization': functions.adaptive_instance_normalization})
    return fusion.NormInteraction(channel=channels)


def sa_gate(channels):
    source = checked_nodes('sagate', ['FilterLayer', 'FSP', 'SAGate'])
    return source.SAGate(channels, channels, reduction=16)
