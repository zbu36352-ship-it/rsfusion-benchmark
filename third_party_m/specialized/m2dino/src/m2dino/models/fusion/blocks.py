import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. 基础组件 (Basic Building Blocks)
# ==========================================

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积：大幅降低参数量和计算量
    Standard Conv: C_in * C_out * K * K
    DS Conv: C_in * 1 * K * K + C_in * C_out * 1 * 1
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   padding=padding, dilation=dilation,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class ChannelAttention(nn.Module):
    """SE-Block style Channel Attention"""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(self.avg_pool(x))
        return x * w


class EfficientSpatialAttention(nn.Module):
    """Factorized spatial attention used by the CSDF refinement block."""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        # 压缩通道 2 -> 1 (Max + Avg)
        # Prompt logic: 2 -> 2 -> 1
        self.conv_h = nn.Conv2d(2, 2, (kernel_size, 1), padding=(padding, 0), bias=False)
        self.conv_w = nn.Conv2d(2, 1, (1, kernel_size), padding=(0, padding), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)

        x_cat = self.conv_h(x_cat)
        x_cat = F.relu(x_cat, inplace=True)
        x_cat = self.conv_w(x_cat)

        return x * self.sigmoid(x_cat)


# ==========================================
# 2. 核心模块 A: CSDF Module (Optimized)
# ==========================================

class DenseMultiScaleBlock(nn.Module):
    """
    优化版密集多尺度块：使用 Depthwise Separable Conv
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = out_channels // 2  # 内部降维以节省显存

        # Branch 1: Dilation 6
        self.d6 = DepthwiseSeparableConv(in_channels, mid_channels, 3, padding=6, dilation=6)

        # Branch 2: Dilation 12 (Input: x + d6)
        # Input channels: in_channels (x) + mid_channels (feat1)
        self.d12 = DepthwiseSeparableConv(in_channels + mid_channels, mid_channels, 3, padding=12, dilation=12)

        # Branch 3: Dilation 18 (Input: x + d6 + d12)
        # Input channels: in_channels + mid_channels + mid_channels
        self.d18 = DepthwiseSeparableConv(in_channels + mid_channels * 2, mid_channels, 3, padding=18, dilation=18)

        # Final Fusion
        # Concatenation of feat1, feat2, feat3 -> mid_channels * 3
        self.project = nn.Conv2d(mid_channels * 3, out_channels, 1, bias=False)

    def forward(self, x):
        feat1 = self.d6(x)

        cat1 = torch.cat([x, feat1], dim=1)
        feat2 = self.d12(cat1)

        cat2 = torch.cat([x, feat1, feat2], dim=1)
        feat3 = self.d18(cat2)

        out = torch.cat([feat1, feat2, feat3], dim=1)
        return self.project(out)


class CSDFModule(nn.Module):
    """
    最终组装：Channel + Spatial + Dense Fusion
    """

    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = EfficientSpatialAttention()
        self.dense = DenseMultiScaleBlock(in_channels, in_channels)

        # 最后的融合权重（可学习）
        self.weights = nn.Parameter(torch.ones(3))

    def forward(self, x):
        # 三路并行
        x_c = self.ca(x)
        x_s = self.sa(x)
        x_d = self.dense(x)

        # 加权融合 (归一化权重防止数值爆炸)
        w = F.softmax(self.weights, dim=0)
        return w[0] * x_c + w[1] * x_s + w[2] * x_d + x  # +x 为残差连接
