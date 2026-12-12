import ast
import importlib.util
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PAPER_METHODS = {'aff', 'iaff', 'cmx', 'asanet', 'pad', 'esanet_se', 'phfnet_amf', 'sa_gate'}


def upstream(name):
    path = ROOT / 'third_party' / f'{name}.py'
    if not path.exists():
        raise RuntimeError('Missing upstream source. Run python tools/fetch_sources.py')
    record=json.loads((ROOT/'third_party/source_manifest.json').read_text())[name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
        raise RuntimeError(f'Author source hash mismatch: {name}; review before running')
    if name == 'asanet_layers':
        # Keep author class bodies unchanged; exclude unrelated framework classes.
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in {'SFM', 'CFM', 'MLP'}]
        namespace = {'torch': torch, 'nn': nn, 'F': torch.nn.functional}
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.drop import build_dropout
        namespace.update(ConvModule=ConvModule, build_dropout=build_dropout)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        return type('Source', (), namespace)
    spec = importlib.util.spec_from_file_location('upstream_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Fusion(nn.Module):
    """Contract: pair BCHW -> corrected pair, fused BCHW; scalar auxiliary loss."""
    def __init__(self, name, channels):
        super().__init__()
        self.name = name
        self.channels = channels
        self.aux_loss = None
        if name == 'concat':
            self.block = nn.Conv2d(channels * 2, channels, 1)
        elif name in {'aff', 'iaff'}:
            source = upstream('aff')
            self.block = (source.AFF if name == 'aff' else source.iAFF)(channels=channels)
            # Keep even the author's unused global_att2 parameters in iAFF.
            # Registered parameter counts and checkpoints must match the source.
        elif name == 'cmx':
            source = upstream('cmx')
            self.rectify = source.FeatureRectifyModule(channels)
            self.block = source.FeatureFusionModule(channels, num_heads=8)
        elif name == 'asanet':
            source = upstream('asanet_layers')
            self.rectify = source.SFM(channels)
            self.block = source.CFM(channels)
        elif name == 'esanet_se':
            from .nine_author_modules import esanet_se
            self.block = esanet_se(channels)
        elif name == 'phfnet_amf':
            from .nine_author_modules import phfnet_amf
            self.block = phfnet_amf(channels)
        elif name == 'sa_gate':
            from .nine_author_modules import sa_gate
            self.block = sa_gate(channels)
        elif name == 'pad':
            self.block = upstream('pad').PAD_module(channels)
        elif name not in {'add', 'mean'}:
            raise ValueError(f'Unsupported method {name}. No substitute is registered under a paper name.')

    def specification(self):
        details={'name':self.name,'channels':self.channels,
                 'registered_parameters':sum(p.numel() for p in self.parameters()),
                 'author_unused_parameters':sum(p.numel() for n,p in self.named_parameters() if '.global_att2.' in n)}
        if self.name in {'aff','iaff'}:details.update(reduction=4,global_att2_registered=self.name=='iaff',global_att_reused_in_iaff=self.name=='iaff')
        elif self.name=='cmx':details.update(frm_reduction=1,lambda_c=.5,lambda_s=.5,ffm_reduction=1,num_heads=8,norm='BatchNorm2d')
        elif self.name=='asanet':details.update(sfm_reduction=16,sfm_hidden=max(32,self.channels//16),cfm_mlp_expansion=4,cfm_drop=0.0,norm='BatchNorm2d',cfm_activation='ReLU6')
        elif self.name=='pad':details.update(penalty_weight=.1,reduction=8,radius_initial=.1,temperature=10,activation='LeakyReLU',precision_policy='whole PAD block float32; cast output back to input dtype',penalty_in_inference=True)
        elif self.name=='esanet_se':details.update(reduction=16,independent_se=True,aggregation='sum',source_class='SqueezeAndExciteFusionAdd')
        elif self.name=='phfnet_amf':details.update(source_class='NormInteraction',eps=1e-5,variance='torch.var default correction=1',style_conv_bias=False,normalization='author BatchNorm2d',aggregation='sum aligned streams')
        elif self.name=='sa_gate':details.update(reduction=16,softmax_dim=1,merge_inputs='original streams',returns='author updated pair + merge; feedback controlled by model config',source_class='SAGate')
        return details

    def forward(self, a, b):
        if a.shape != b.shape:
            raise ValueError('Fusion input shapes must match')
        self.aux_loss = a.new_zeros(())
        if self.name in {'cmx', 'asanet'}:
            a, b = self.rectify(a, b)
        if self.name == 'add':
            z = a + b
        elif self.name == 'mean':
            z = (a + b) / 2
        elif self.name == 'concat':
            z = self.block(torch.cat((a, b), 1))
        elif self.name == 'sa_gate':
            streams, z = self.block([a, b])
            a, b = streams
        elif self.name == 'pad':
            # FFT stays float32, including with mixed precision elsewhere.
            with torch.autocast(device_type=a.device.type, enabled=False):
                z = self.block(a.float(), b.float())
                self.aux_loss = self.block.penalty_loss
            z = z.to(a.dtype)
        else:
            z = self.block(a, b)
        return a, b, z
