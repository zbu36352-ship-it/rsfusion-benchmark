import torch.nn as nn

from ..fusion.blocks import ChannelAttention, DenseMultiScaleBlock


class AuxiliaryExpert(nn.Module):
    """Encode the auxiliary modality at shallow and token-aligned resolutions."""

    def __init__(self, in_chans=1):
        super().__init__()
        self.s1 = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=7, stride=4, padding=3, bias=True),
            nn.ReLU(inplace=True),
        )
        self.s2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.s3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        self.dense_multiscale = DenseMultiScaleBlock(in_channels=128, out_channels=128)
        self.channel_attn = ChannelAttention(in_channels=128)

        self.out_feature = nn.Sequential(
            nn.Conv2d(128, 128, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 1024, 1),
        )
        self.out_gate = nn.Sequential(
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x4 = self.s1(x)
        x8 = self.s2(x4)
        x16 = self.s3(x8)

        refined = self.dense_multiscale(x16)
        refined = self.channel_attn(refined)
        x16 = x16 + refined

        feat = self.out_feature(x16)
        gate = self.out_gate(x16)
        return x4, feat, gate
