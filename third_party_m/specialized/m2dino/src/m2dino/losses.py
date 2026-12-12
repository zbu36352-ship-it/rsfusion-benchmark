"""Segmentation losses used by the paper protocol.

The full M2-DINO objective is

    L = L_CE + lambda_dice * L_Dice + lambda_boundary * L_Boundary

with ``lambda_dice=1.0`` and ``lambda_boundary=0.5`` in the reported full
configuration.  The boundary term applies fixed Sobel filters to multiclass
probability maps and one-hot targets, aggregates class-wise edge responses,
and minimizes their mean-squared error.  The Sobel kernels are fixed, so the
operation remains differentiable with respect to the predicted probabilities.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MulticlassDiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, eps: float = 1e-6):
        super().__init__()
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)

        valid = target != self.ignore_index
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target.long(), num_classes=num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.to(dtype=probs.dtype)

        valid_f = valid.unsqueeze(1).to(dtype=probs.dtype)
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=dims)
        denominator = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        dice = (2.0 * intersection + self.eps) / (denominator + self.eps)
        return 1.0 - dice.mean()


class SobelBoundaryLoss(nn.Module):
    """Fixed-Sobel multiclass boundary regression loss."""

    def __init__(self, ignore_index: int = 255, eps: float = 1e-6):
        super().__init__()
        self.ignore_index = ignore_index
        self.eps = eps
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

    def _edge_response(self, maps: torch.Tensor) -> torch.Tensor:
        channels = maps.shape[1]
        kx = self.sobel_x.to(dtype=maps.dtype).repeat(channels, 1, 1, 1)
        ky = self.sobel_y.to(dtype=maps.dtype).repeat(channels, 1, 1, 1)
        grad_x = F.conv2d(maps, kx, padding=1, groups=channels)
        grad_y = F.conv2d(maps, ky, padding=1, groups=channels)
        per_class = torch.sqrt(grad_x.square() + grad_y.square() + self.eps)
        return per_class.sum(dim=1, keepdim=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)

        valid = target != self.ignore_index
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target.long(), num_classes=num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.to(dtype=probs.dtype)

        valid_f = valid.unsqueeze(1).to(dtype=probs.dtype)
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        pred_edge = self._edge_response(probs)
        target_edge = self._edge_response(one_hot)
        squared_error = (pred_edge - target_edge).square() * valid_f
        return squared_error.sum() / valid_f.sum().clamp_min(1.0)


class M2DINOSegmentationLoss(nn.Module):
    def __init__(
        self,
        ignore_index: int = 255,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.5,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = MulticlassDiceLoss(ignore_index=ignore_index)
        self.boundary = SobelBoundaryLoss(ignore_index=ignore_index)
        self.dice_weight = float(dice_weight)
        self.boundary_weight = float(boundary_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target.long())
        dice = self.dice(logits, target)
        boundary = self.boundary(logits, target)
        return ce + self.dice_weight * dice + self.boundary_weight * boundary
