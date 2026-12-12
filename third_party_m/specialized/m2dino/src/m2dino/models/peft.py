"""Parameter-efficient fine-tuning utilities for controlled reviewer baselines.

The default M2-DINO path does not depend on this module. LoRA and conventional
adapter modules are only injected when explicitly requested from the training
CLI, so the released M2-DINO checkpoint key layout stays unchanged.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wrap an existing linear layer with a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float | None = None):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / rank

        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


class ResidualAdapter(nn.Module):
    """Conventional bottleneck adapter: x + Up(GELU(Down(LN(x))))."""

    def __init__(self, dim: int, bottleneck_dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.act(self.down(self.norm(x))))


def inject_lora_into_vit(backbone: nn.Module, rank: int = 8) -> int:
    """Inject LoRA into qkv/proj attention linears of every ViT block.

    Returns the number of wrapped linear layers.
    """

    wrapped = 0
    for block in backbone.blocks:
        for name in ("qkv", "proj"):
            layer = getattr(block.attn, name, None)
            if isinstance(layer, nn.Linear):
                setattr(block.attn, name, LoRALinear(layer, rank=rank))
                wrapped += 1
    return wrapped


def mark_only_lora_trainable(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        param.requires_grad = "lora_a" in name or "lora_b" in name
