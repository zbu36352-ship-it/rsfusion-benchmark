import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLateralModule(nn.Module):
    """Gated lateral fusion for adjacent levels of the decoder pyramid."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lateral_conv = nn.Conv2d(in_channels, out_channels, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, lateral_feat, upsampled_feat):
        lat = self.lateral_conv(lateral_feat)
        if lat.shape[-2:] != upsampled_feat.shape[-2:]:
            upsampled_feat = F.interpolate(upsampled_feat, size=lat.shape[-2:], mode="nearest")

        weights = self.gate(torch.cat([lat, upsampled_feat], dim=1))
        return lat * weights[:, 0:1] + upsampled_feat * weights[:, 1:2]
