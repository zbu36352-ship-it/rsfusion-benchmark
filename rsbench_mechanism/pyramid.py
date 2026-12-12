"""Shared-host pyramid mechanisms using SHA-checked author operators.

These are declared topology transfers, not native networks. No decoder/backbone
from the source models is instantiated. Dynamic position interpolation is an
explicit adaptation, identical to source at the registered base grid.
"""
import copy
import math
import types
import re
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.pyramid import cmf_source, ftrans_source, phf_source, _module, _source


def _resize_position(position, height, width):
    n = position.shape[1]
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError('Registered position table must have a square base grid')
    if (height, width) == (side, side):
        return position
    return F.interpolate(position.transpose(1, 2).reshape(1, -1, side, side),
                         size=(height, width), mode='bicubic', align_corners=False).flatten(2).transpose(1, 2)


def _dynamic_cmf_embedding(self, x):
    if x is None:
        return None
    x = self.patch_embeddings(x)
    h, w = x.shape[-2:]
    return self.dropout(x.flatten(2).transpose(1, 2) + _resize_position(self.position_embeddings, h, w))


class PyramidSchedule(nn.Module):
    def __init__(self):
        super().__init__()
        self.regularizers = {}

    def reset(self):
        self.regularizers = {}

    def before_stage(self, s, a, b):
        return a, b

    def after_stage(self, s, a, b):
        return a, b, a + b

    def readout(self, opt_features, sar_features, z_features):
        return z_features


class CMFMS4(PyramidSchedule):
    def __init__(self, widths, cfg):
        super().__init__()
        if len(widths) != 4:
            raise ValueError('CMF-MS4 consumes exactly four host stages')
        original_mod = cmf_source()  # SHA-check all dependencies before transformation
        # The source hardcodes native four-head channel boundaries. Generalize
        # boundaries only: formulas, ordering, and weight sharing stay unchanged.
        source = _source('ssrs', 'CMFNet/Utils/CMFNet.py')
        source = source.replace('import Config as config', f'import {original_mod.config.__name__} as config')
        mapping = {}
        old_start = new_start = 0
        for old_width, new_width in zip([64,128,256,512], widths):
            if new_width % 4:
                raise ValueError('CMF four channel heads require widths divisible by4')
            for head in range(4):
                mapping[(old_start+head*old_width//4,old_start+(head+1)*old_width//4)] = (
                    new_start+head*new_width//4,new_start+(head+1)*new_width//4)
            old_start += old_width
            new_start += new_width
        count = [0]
        def remap(match):
            start,end = mapping[(int(match.group(2)),int(match.group(3)))]
            count[0] += 1
            return f'{match.group(1)}[:, :, {start}:{end}]'
        source = re.sub(r'(emb_all[d]?)\[:, :, (\d+):(\d+)\]',remap,source)
        if count[0] != 96:
            raise RuntimeError(f'CMF pinned channel-slice count changed: {count[0]}')
        mod = _module('cmf_host_'+'_'.join(map(str,widths)),source)
        config = mod.config.get_CTranS_config()
        config.KV_size = sum(widths)
        base_size = int(cfg.get('image_size', 256))
        if base_size % 32:
            raise ValueError('CMF-MS4 base image size must be divisible by 32')
        self.cross = mod.ChannelTransformer_cross(config, False, base_size // 4, list(widths), [8, 4, 2, 1])
        self.self_attention = mod.ChannelTransformer(config, False, base_size // 4, list(widths), [8, 4, 2, 1])
        for module in self.modules():
            if isinstance(module, mod.Channel_Embeddings):
                module.forward = types.MethodType(_dynamic_cmf_embedding, module)
        self.metadata = dict(method='CMF-MS4', transfer_grade='B', feedback='none',
            host_widths=list(widths), patch_sizes=[8,4,2,1], cross_layers=4, self_layers=4,
            base_grid=base_size//32, position_resize='bicubic_align_corners_false',
            readout='optical_self_after_joint_cross; source aux cross output intentionally unused',
            omitted=['native fifth encoder stage', 'SegNet decoder'],
            preserved_source_quirks=['own-query_other-key_own-value', 'key[0]/value[0] reuse'],
            channel_slice_adaptation='native head slices remapped to each host stage quarter')

    def readout(self, opt_features, sar_features, z_features):
        if len(opt_features) != 4 or len(sar_features) != 4:
            raise ValueError('CMF-MS4 requires both complete four-stage pyramids')
        if any(a.shape[-2] % p or a.shape[-1] % p for a,p in zip(opt_features,[8,4,2,1])):
            raise ValueError('CMF-MS4 stage maps must be divisible by fixed patches [8,4,2,1]')
        common_grids = [tuple(v//p for v in a.shape[-2:]) for a,p in zip(opt_features,[8,4,2,1])]
        if len(set(common_grids)) != 1 or common_grids[0][0] != common_grids[0][1]:
            raise ValueError('Author CMF reconstruction requires one common square token grid')
        cross = self.cross(*opt_features, *sar_features)
        return list(self.self_attention(*cross[:4])[:4])


class FTransSFFBridge(PyramidSchedule):
    def __init__(self, widths, cfg):
        super().__init__()
        mod = ftrans_source()
        res = _module('ftrans_resnet', _source('ssrs', 'FTransUNet/model/vit_seg_modeling_resnet_skip.py'))
        self.sff = nn.ModuleList([res.SqueezeAndExciteFusionAdd(c) for c in widths])
        config = copy.deepcopy(mod.CONFIGS['R50-ViT-B_16'])
        config.hidden_size = widths[-1]
        config.transformer.mlp_dim = 4 * widths[-1]
        # Native 12 heads when divisible; R18 host C512 uses 8, explicitly declared.
        heads = 12 if widths[-1] % 12 == 0 else 8
        if widths[-1] % heads:
            raise ValueError('Top bridge host width must divide the registered attention head count')
        config.transformer.num_heads = heads
        config.transformer.num_layers = 12
        self.encoder = mod.Encoder(config, False)
        self.patch_opt = nn.Conv2d(widths[-1], widths[-1], 1)
        self.patch_sar = nn.Conv2d(widths[-1], widths[-1], 1)
        grid = int(cfg.get('image_size',256)) // 32
        self.position_embeddings = nn.Parameter(torch.zeros(1, grid*grid, widths[-1]))
        self.dropout = nn.Dropout(config.transformer.dropout_rate)
        self.metadata = dict(method='FTrans-SFF+MBA', transfer_grade='B', host_widths=list(widths),
            feedback='optical_only_all_four_stages', bridge_modes=['sa']*3+['mba']*6+['sa']*3,
            bridge_hidden=widths[-1], bridge_mlp_ratio=4, bridge_heads=heads,
            bridge_token_stride=32, shared_position_embeddings=True,
            position_resize='bicubic_align_corners_false',
            readout='S1..3 SFF-optical; S4 encoded_optical+encoded_auxiliary',
            omitted=['native FuseResNetV2', 'native decoder'],
            adaptations=['four host-stage SFF vs source stem+three-stage placement',
                         'host C4 hidden and stride32 top grid replace native hidden768 stride16'])

    def after_stage(self, s, a, b):
        fused = self.sff[s](a,b)
        return fused, b, fused

    def readout(self, opt_features, sar_features, z_features):
        a,b = opt_features[-1],sar_features[-1]
        h,w = a.shape[-2:]
        pos = _resize_position(self.position_embeddings,h,w)
        x = self.dropout(self.patch_opt(a).flatten(2).transpose(1,2)+pos)
        y = self.dropout(self.patch_sar(b).flatten(2).transpose(1,2)+pos)
        x,y,_ = self.encoder(x,y)
        return list(z_features[:3])+[(x+y).transpose(1,2).reshape(a.shape[0],a.shape[1],h,w)]


class PHFAMFGRU(PyramidSchedule):
    def __init__(self,widths,cfg):
        super().__init__()
        mod = phf_source()
        self.se_opt = nn.ModuleList([mod.SEBlock(c,4) for c in widths])
        self.se_sar = nn.ModuleList([mod.SEBlock(c,4) for c in widths])
        self.amf = nn.ModuleList([mod.NormInteraction(c) for c in widths])
        self.top = mod.conv1x1_bn_relu(widths[-1],widths[-1])
        self.gru = nn.ModuleList([mod.convGRU(widths[i],widths[i-1],widths[i-1]) for i in [3,2,1]])
        # Author's train script applies Xavier to these layer types.
        for layer in self.modules():
            if isinstance(layer,(nn.Conv2d,nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
        self.metadata = dict(method='PHF-AMF+iConvGRU', transfer_grade='B',host_widths=list(widths),
            feedback='SE-conditioned two streams; AMF/GRU readout only', se_ratio=4,
            amf_statistics='torch.var correction1; eps1e-5', gru_count=3,
            readout='all four coarse-to-fine hidden states', initialization='author Xavier conv/linear',
            omitted=['native feature convolutions','native sparse classification head'],
            adaptations=['host channels replace32/64/64/96','four hidden states feed common FPN'])

    def after_stage(self,s,a,b):
        a,b = self.se_opt[s](a),self.se_sar[s](b)
        return a,b,self.amf[s](a,b)

    def readout(self,opt_features,sar_features,z_features):
        hidden = self.top(z_features[-1])
        result = [hidden]
        for gru,fine in zip(self.gru,reversed(z_features[:-1])):
            hidden = F.interpolate(hidden,size=fine.shape[-2:],mode='bilinear',align_corners=False)
            hidden = gru(hidden,fine)
            result.append(hidden)
        return list(reversed(result))


def build_pyramid(method,widths,cfg):
    key=method.lower().replace('-','_').replace('+','_')
    cls = {'cmf_ms4':CMFMS4,'cmfnet_ms4':CMFMS4,'cmfnet':CMFMS4,
           'ftrans_sff_mba':FTransSFFBridge,'ftransunet':FTransSFFBridge,'ftrans':FTransSFFBridge,
           'phf_amf_iconvgru':PHFAMFGRU,'phfnet':PHFAMFGRU,'phf':PHFAMFGRU}.get(key)
    return cls(tuple(widths),cfg) if cls else None
