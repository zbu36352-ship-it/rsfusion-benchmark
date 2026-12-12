"""Posterior-rule adaptation of Ayana-Inria/BAS_UAV_satellite_fusion (GPL-3.0).

Vectorizes pixelwise_prob_fus_EM's log posterior + log(C posterior) - log prior.
Aligned equal-resolution / common-class setting only. No EM or PGM claim.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PosteriorFusion(nn.Module):
    def __init__(self, classes, prior=None, conditional=None, eps=1e-12):
        super().__init__()
        self.eps = eps
        self.register_buffer('prior', torch.full((classes,), 1 / classes))
        self.register_buffer('prior_fitted', torch.tensor(False))
        self._prior_ready = False
        matrix = torch.eye(classes) if conditional is None else torch.tensor(conditional, dtype=torch.float32)
        if matrix.shape != (classes, classes) or not torch.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError('Conditional matrix must be finite nonnegative K x K')
        if not torch.allclose(matrix.sum(0), torch.ones(classes), atol=1e-6):
            raise ValueError('Conditional P(target|source) columns must sum to one')
        self.register_buffer('conditional', matrix)
        if prior is not None:
            self.set_prior(prior)

    def set_prior(self, prior):
        p = torch.as_tensor(prior, dtype=self.prior.dtype, device=self.prior.device)
        if p.shape != self.prior.shape or not torch.isfinite(p).all() or (p <= 0).any():
            raise ValueError('Prior must contain K strictly positive finite values')
        self.prior.copy_(p / p.sum())
        self.prior_fitted.fill_(True)
        self._prior_ready = True

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        # Synchronize once on checkpoint load, never once per inference step.
        self._prior_ready = bool(self.prior_fitted.detach().cpu())

    def from_probabilities(self, opt_p, sar_p):
        if not self._prior_ready:
            raise RuntimeError('DF-FCN requires a train-only fitted prior (or an explicit ablation prior)')
        if opt_p.shape != sar_p.shape or opt_p.ndim != 4 or opt_p.shape[1] != len(self.prior):
            raise ValueError('Expected aligned BCHW posteriors in the same K classes')
        mapped = torch.einsum('ij,bjhw->bihw', self.conditional, sar_p)
        # Match upstream's +1e-12 rather than silently substituting a different rule.
        scores = ((opt_p + self.eps).log() + (mapped + self.eps).log()
                  - (self.prior[None, :, None, None] + self.eps).log())
        return scores.log_softmax(1)

    def forward(self, opt_logits, sar_logits):
        return self.from_probabilities(F.softmax(opt_logits.float(), 1), F.softmax(sar_logits.float(), 1))
