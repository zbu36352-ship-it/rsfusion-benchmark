"""Two independent R18+FPN64 branches, interacting only at class outputs."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

from rsbench.model import Encoder, FPNHead
from .efn import evidence_from_logits, fuse_alpha, reciprocal_loss
from .df_fcn import PosteriorFusion

METHODS = ('efn', 'df_fcn')


class DecisionBenchmarkModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.get('method') not in METHODS:
            raise ValueError('Decision method must be efn or df_fcn')
        if cfg.get('backbone', 'resnet18') != 'resnet18':
            raise ValueError('This adapter is the ResNet18 decision track')
        self.cfg, self.method = copy.deepcopy(cfg), cfg['method']
        seed = cfg.get('init_seed', 2026)
        pretrained = cfg.get('pretrained', True)
        self.opt_encoder = Encoder(cfg['opt_channels'], pretrained, seed)
        self.sar_encoder = Encoder(cfg['sar_channels'], pretrained, seed + 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2)
            self.opt_head = FPNHead(cfg['classes'])
        self.sar_head = copy.deepcopy(self.opt_head)
        options = cfg.get('decision', {})
        self.evidence_floor = float(options.get('evidence_floor', 1e-4))
        if self.evidence_floor <= 0:
            raise ValueError('Evidence floor must be positive')
        if self.method == 'df_fcn':
            self.fusion = PosteriorFusion(cfg['classes'], options.get('prior'), options.get('conditional'))
        self._training_state = None

    @staticmethod
    def _encode(encoder, image):
        x, features = encoder.stem(image), []
        for stage in encoder.stages:
            x = stage(x)
            features.append(x)
        return features

    def branch_logits(self, opt, sar):
        if opt.ndim != 4 or sar.ndim != 4 or opt.shape[0] != sar.shape[0] or opt.shape[-2:] != sar.shape[-2:]:
            raise ValueError('Decision track requires aligned BCHW input pairs')
        size = opt.shape[-2:]
        return (self.opt_head(self._encode(self.opt_encoder, opt), size),
                self.sar_head(self._encode(self.sar_encoder, sar), size))

    def fuse_logits(self, z_opt, z_sar):
        with torch.autocast(device_type=z_opt.device.type, enabled=False):
            if self.method == 'efn':
                a = evidence_from_logits(z_opt, self.evidence_floor)
                b = evidence_from_logits(z_sar, self.evidence_floor)
                fused = fuse_alpha(a, b)
                # Dirichlet mean, argmax-identical to author's fused evidence.
                return fused.log() - fused.sum(1, keepdim=True).log(), (a, b, fused)
            output = self.fusion(z_opt, z_sar)
            return output, (z_opt.float(), z_sar.float())

    def forward(self, opt, sar):
        output, state = self.fuse_logits(*self.branch_logits(opt, sar))
        self._training_state = state if self.training else None
        return output

    def training_loss(self, target):
        if not self.training or self._training_state is None:
            raise RuntimeError('training_loss requires a preceding training forward')
        if self.method == 'efn':
            losses = [reciprocal_loss(alpha, target) for alpha in self._training_state]
            parts = dict(zip(('opt_reciprocal', 'sar_reciprocal', 'fused_reciprocal'), losses))
        else:
            valid = bool((target != 255).any())
            losses = [F.cross_entropy(z, target, ignore_index=255) if valid else z.sum() * 0
                      for z in self._training_state]
            parts = dict(zip(('opt_ce', 'sar_ce'), losses))
        # DF: independent branch CE, no gradient coupling through posterior fusion.
        # EFN: both branch terms plus CORRECTED fused reciprocal supervision.
        return sum(losses), parts

    def specification(self):
        return dict(method=self.method, track='PURE_DECISION_RESNET18_FPN64_ADAPTED_V1',
                    independent_branches=True, feature_interaction=False,
                    output='normalized_log_probabilities_BKHW',
                    loss=('sum(opt,sar,fused) reciprocal; fixed author fused-loss index'
                          if self.method == 'efn' else 'sum(opt_CE,sar_CE); independent branch supervision'),
                    adaptation=('dense EFN rule; algebraic vectorization and evidence floor'
                                if self.method == 'efn' else 'aligned common-class posterior rule, C=I by default; no EM/PGM'))
