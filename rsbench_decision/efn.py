"""Dense adaptation of gaopiaoliang/Evidential (MIT); see source_manifest.json.

The author's risk-weighted rule is preserved, NOT replaced by Dempster's rule.
Training explicitly fixes the published final-loss index to use fused alpha.
"""
import torch
from torch.nn import functional as F


def fuse_alpha(a, b, eps=1e-12):
    """BCHW -> BCHW. Algebraically identical to Evidence_fusion off singularities.

    Author: b_f = numerator / D; u_f = r_a*r_b / D;
    alpha_f = 1 + K*b_f/u_f. Cancel D to avoid an O(K^2) outer product.
    r=sum(belief) equals 1-K/sum(alpha), with less subtractive cancellation.
    The author is undefined when a view has zero evidence. Denominator clipping
    is an explicit numerical extension; alpha=1 only when BOTH views are zero.
    A single zero view can produce very large alpha. The model's positive
    evidence floor prevents that boundary in ordinary forwards.
    """
    if a.shape != b.shape or a.ndim != 4 or a.shape[1] < 2:
        raise ValueError('EFN expects matching BCHW alpha, K>=2')
    k = a.shape[1]
    ba = (a - 1) / a.sum(1, keepdim=True)
    bb = (b - 1) / b.sum(1, keepdim=True)
    ra, rb = ba.sum(1, keepdim=True), bb.sum(1, keepdim=True)
    numerator = ba * bb + ba * ra + bb * rb
    return 1 + k * numerator / (ra * rb).clamp_min(eps)


def reciprocal_loss(alpha, target, ignore_index=255, eps=1e-12):
    """Author reciprocal_Loss on valid pixels only, reduced over valid pixels."""
    valid = target != ignore_index
    if not bool(valid.any()):
        return alpha.sum() * 0
    a = alpha.permute(0, 2, 3, 1)[valid]
    y = target[valid]
    k = a.shape[1]
    if bool(((y < 0) | (y >= k)).any()):
        raise ValueError('Target outside class range')
    onehot = F.one_hot(y, num_classes=k).to(a.dtype)
    modified = (a - 1) * (1 - onehot) + 1
    fit = (onehot * (torch.digamma(a.sum(1, keepdim=True)) - torch.digamma(a))).sum(1)
    denominator = ((1 - onehot) * (
        torch.digamma(modified.sum(1, keepdim=True)) - torch.digamma(modified))).sum(1)
    return (fit + denominator.clamp_min(eps).reciprocal()).mean()


def evidence_from_logits(logits, floor=1e-4):
    # Explicit FP32 island under AMP; a positive floor avoids alpha rounding to 1.
    return F.softplus(logits.float()) + floor + 1
