# Copyright (c) 2024 LiuBo. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# 2024.12.2版本(TSAM-V2)

import math

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

import paddle.nn.initializer as paddle_init
from paddleseg.models.backbones.transformer_utils import *


class GatedFusionMoudle(nn.Layer):

    def __init__(self, dim):
        super(GatedFusionMoudle, self).__init__()

        self.gate = nn.Sequential(
            nn.Conv2D(2 * dim, dim, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x, y):
        # B 2C H W
        out = paddle.concat([x, y], axis=1)
        # B C H W
        G = self.gate(out)
        PG = x * G
        FG = y * (1 - G)
        merge = PG + FG  # TODO:
        return merge

# Feature Rectification
class ChannelWeights(nn.Layer):
    def __init__(self, dim, reduction=1):
        super(ChannelWeights, self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2D(1)
        # self.avg_pool_2 = nn.AdaptiveAvgPool2D(1)
        self.max_pool = nn.AdaptiveMaxPool2D(1)
        # self.max_pool_2 = nn.AdaptiveMaxPool2D(1)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim * 4, self.dim * 4 // reduction),
            nn.ReLU(),
            nn.Linear(self.dim * 4 // reduction, self.dim * 2),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = paddle.concat((x1, x2), axis=1)
        avg = self.avg_pool(x).reshape([B, self.dim * 2])
        max = self.max_pool(x).reshape([B, self.dim * 2])
        y = paddle.concat((avg, max), axis=1)
        y = self.mlp(y).reshape([B, self.dim * 2, 1])
        channel_weights = y.reshape([B, 2, self.dim, 1, 1]).transpose([1, 0, 2, 3, 4])  # 2 B C 1 1
        return channel_weights


class SpatialWeights(nn.Layer):
    def __init__(self, dim, reduction=1):
        super(SpatialWeights, self).__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Conv2D(self.dim * 2, self.dim // reduction, kernel_size=1),
            nn.ReLU(),
            nn.Conv2D(self.dim // reduction, 2, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = paddle.concat((x1, x2), axis=1)
        spatial_weights = self.mlp(x).reshape([B, 2, 1, H, W]).transpose([1, 0, 2, 3, 4])  # 2 B 1 H W
        return spatial_weights


class FeatureRectificationModule(nn.Layer):
    def __init__(self, dim, reduction=1, lambda_c=.5, lambda_s=.5):
        super(FeatureRectificationModule, self).__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)

    def forward(self, x1, x2):
        channel_weights = self.channel_weights(x1, x2)
        spatial_weights = self.spatial_weights(x1, x2)
        out_x1 = x1 + self.lambda_c * channel_weights[1] * x2 + self.lambda_s * spatial_weights[1] * x2
        out_x2 = x2 + self.lambda_c * channel_weights[0] * x1 + self.lambda_s * spatial_weights[0] * x1
        return out_x1, out_x2


class CrossAttention(nn.Layer):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None):
        super(CrossAttention, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.kv1 = nn.Linear(dim, dim * 2, bias_attr=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias_attr=qkv_bias)

    def forward(self, x1, x2):
        B, N, C = x1.shape
        q1 = x1.reshape([B, -1, self.num_heads, C // self.num_heads]).transpose([0, 2, 1, 3])
        q2 = x2.reshape([B, -1, self.num_heads, C // self.num_heads]).transpose([0, 2, 1, 3])
        k1, v1 = self.kv1(x1).reshape([B, -1, 2, self.num_heads, C // self.num_heads]).transpose([2, 0, 3, 1, 4])
        k2, v2 = self.kv2(x2).reshape([B, -1, 2, self.num_heads, C // self.num_heads]).transpose([2, 0, 3, 1, 4])

        ctx1 = (k1.transpose([0, 1, 3, 2]) @ v1) * self.scale
        ctx1 = F.softmax(ctx1, axis=-2)
        ctx2 = (k2.transpose([0, 1, 3, 2]) @ v2) * self.scale
        ctx2 = F.softmax(ctx2, axis=-2)

        x1 = (q1 @ ctx2).transpose([0, 2, 1, 3]).reshape([B, N, C])
        x2 = (q2 @ ctx1).transpose([0, 2, 1, 3]).reshape([B, N, C])

        return x1, x2

class CrossAttentionV2(nn.Layer):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_scale=None):
        super(CrossAttentionV2, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias_attr=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias_attr=qkv_bias)
        self.attn_drop = nn.Dropout(p=0.1)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(p=0.1)

        self.softmax = nn.Softmax(axis=-1)

    def forward(self, x1, x2):
        B, N, C = x1.shape

        q = self.q(x1).reshape([B, N, 1, self.num_heads, C // self.num_heads]).transpose([2, 0, 3, 1, 4])
        kv = self.kv(x2).reshape([B, N, 2, self.num_heads, C // self.num_heads]).transpose([2, 0, 3, 1, 4])  # 2 B nh N dim
        q, k, v = q[0], kv[0], kv[1]  # B nh N

        q = q * self.scale
        attn = paddle.mm(q, k.transpose([0, 1, 3, 2]))  # 2 B nh N N
        attn = self.softmax(attn)

        # dropout
        attn = self.attn_drop(attn)

        x = paddle.mm(attn, v).transpose([0, 2, 1, 3]).reshape(B, N, C)
        x = self.proj(x)
        # dropout
        x = self.proj_drop(x)

        return x


class CrossPath(nn.Layer):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.channel_proj1 = nn.Linear(dim, dim // reduction * 2)
        self.channel_proj2 = nn.Linear(dim, dim // reduction * 2)
        self.act1 = nn.ReLU()
        self.act2 = nn.ReLU()
        self.cross_attn = CrossAttention(dim // reduction, num_heads=num_heads)
        self.end_proj1 = nn.Linear(dim // reduction * 2, dim)
        self.end_proj2 = nn.Linear(dim // reduction * 2, dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(self, x1, x2):
        y1, u1 = self.act1(self.channel_proj1(x1)).chunk(2, axis=-1)
        y2, u2 = self.act2(self.channel_proj2(x2)).chunk(2, axis=-1)
        v1, v2 = self.cross_attn(u1, u2)
        y1 = paddle.concat((y1, v1), axis=-1)
        y2 = paddle.concat((y2, v2), axis=-1)
        out_x1 = self.norm1(x1 + self.end_proj1(y1))
        out_x2 = self.norm2(x2 + self.end_proj2(y2))
        return out_x1, out_x2

# for CMX
class ChannelEmbedV0(nn.Layer):
    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2D):
        super(ChannelEmbedV0, self).__init__()
        self.out_channels = out_channels
        self.residual = nn.Conv2D(in_channels, out_channels, kernel_size=1, bias_attr=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2D(in_channels, out_channels//reduction, kernel_size=1, bias_attr=True),
            nn.Conv2D(out_channels//reduction, out_channels//reduction, kernel_size=3, stride=1, padding=1, bias_attr=True, groups=out_channels//reduction),
            nn.ReLU(),
            nn.Conv2D(out_channels//reduction, out_channels, kernel_size=1, bias_attr=True),
            norm_layer(out_channels)
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        B, N, _C = x.shape
        x = x.transpose([0, 2, 1]).reshape([B, _C, H, W])
        residual = self.residual(x)
        x = self.channel_embed(x)
        out = self.norm(residual + x)
        return out

# for dual segformer
class ChannelEmbed(nn.Layer):
    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2D):
        super(ChannelEmbed, self).__init__()
        self.out_channels = out_channels
        self.residual = nn.Conv2D(in_channels, out_channels, kernel_size=1, bias_attr=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2D(in_channels, out_channels//reduction, kernel_size=1, bias_attr=True),
            nn.Conv2D(out_channels//reduction, out_channels//reduction, kernel_size=3, stride=1, padding=1, bias_attr=True, groups=out_channels//reduction),
            nn.ReLU(),
            nn.Conv2D(out_channels//reduction, out_channels, kernel_size=1, bias_attr=True),
            norm_layer(out_channels)
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        # B, N, _C = x.shape
        # x = x.transpose([0, 2, 1]).reshape([B, _C, H, W])
        residual = self.residual(x)
        x = self.channel_embed(x)
        out = self.norm(residual + x)
        return out

# for dual segformer
class FeatureFusionModule(nn.Layer):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.BatchNorm2D):
        super().__init__()
        self.cross = CrossPath(dim=dim, reduction=reduction, num_heads=num_heads)
        self.channel_emb = ChannelEmbed(in_channels=dim*2, out_channels=dim, reduction=reduction, norm_layer=norm_layer)
        self.apply(self._init_weight)

    def _init_weight(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            zeros_(m.bias)
            ones_(m.weight)
        elif isinstance(m, nn.Conv2D):
            fan_out = m._kernel_size[0] * m._kernel_size[1] * m._out_channels
            fan_out //= m._groups
            paddle_init.Normal(0, math.sqrt(2.0 / fan_out))(m.weight)
            if m.bias is not None:
                zeros_(m.bias)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        x1 = x1.flatten(2).transpose([0, 2, 1])  # B N C
        x2 = x2.flatten(2).transpose([0, 2, 1])  # B N C
        x1, x2 = self.cross(x1, x2)
        merge = paddle.concat((x1, x2), axis=-1)
        merge = self.channel_emb(merge, H, W)

        return merge

# 差异增强权重
class DifferentialEnhanciveWeight(nn.Layer):
    def __init__(self, dim, beta=4):
        super(DifferentialEnhanciveWeight, self).__init__()
        self.dim = dim
        self.avg_pooling = nn.AdaptiveAvgPool2D(1)
        # self.max_pooling = nn.AdaptiveAvgPool2D(1)
        self.max_pooling = nn.AdaptiveMaxPool2D(1)
        self.conv1 = nn.Conv2D(self.dim * 2, self.dim, kernel_size=1)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim // beta),
            nn.ReLU(),
            nn.Linear(self.dim // beta, self.dim),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        diff = x1 - x2
        avg = self.avg_pooling(diff)
        max = self.max_pooling(diff)
        y = paddle.concat((avg, max), axis=1)  # B 2C 1 1
        y = self.mlp(self.conv1(y).reshape([B, self.dim]))  # B C
        diff_weights = y.reshape([B, self.dim, 1, 1])  # B C 1 1
        return diff_weights


class FeatureDifferentialEnhanciveModule(nn.Layer):
    def __init__(self, dim, beta=4):
        super(FeatureDifferentialEnhanciveModule, self).__init__()
        self.optical_diff_weights = DifferentialEnhanciveWeight(dim=dim, beta=beta)
        self.sar_diff_weights = DifferentialEnhanciveWeight(dim=dim, beta=beta)

    def forward(self, x1, x2):
        optical_diff_weights = self.optical_diff_weights(x1, x2)
        sar_diff_weights = self.sar_diff_weights(x2, x1)
        out_x1 = x1 + x2 * sar_diff_weights
        out_x2 = x2 + x1 * optical_diff_weights
        return out_x1, out_x2


class DualAsymmetricChannelAttentionModule(nn.Layer):
    def __init__(self, dim, beta=4):
        super(DualAsymmetricChannelAttentionModule, self).__init__()
        self.dim = dim
        self.max_pooling = nn.AdaptiveMaxPool2D(1)
        self.avg_pooling = nn.AdaptiveAvgPool2D(1)
        self.mlp = nn.Sequential(
            nn.Conv2D(4 * self.dim, 4 * self.dim // beta, kernel_size=1),
            nn.ReLU(),
            nn.Conv2D(4 * self.dim // beta, 2 * self.dim, kernel_size=1),
            nn.Softmax()
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        y = paddle.concat((x1, x2), axis=1)
        avg = self.avg_pooling(y)  # B C 1 1
        max = self.max_pooling(y)  # B C 1 1
        y = paddle.concat((avg, max), axis=1)  # B 2C 1 1
        channel_weights = self.mlp(y).reshape([2, B, self.dim, 1, 1])
        out_x1 = x1 * channel_weights[0]
        out_x2 = x2 * channel_weights[1]

        return out_x1, out_x2


class DualAsymmetricSpatialAttentionModule(nn.Layer):
    def __init__(self, dim, beta=1):
        super(DualAsymmetricSpatialAttentionModule, self).__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Conv2D(2, 2 // beta, kernel_size=1),
            nn.ReLU(),
            nn.Conv2D(2 // beta, 2, kernel_size=1),
            nn.Softmax()
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        y = paddle.concat((x1, x2), axis=1)  # B 2C H W
        # y = x1 + x2  # B C H W
        avg = paddle.mean(y, axis=1, keepdim=True)  # B 1 H W
        max = paddle.max(y, axis=1, keepdim=True)   # B 1 H W
        y = paddle.concat((avg, max), axis=1)  # B 2 H W
        spatial_weights = self.mlp(y).reshape([B, 2, 1, H, W]).transpose([1, 0, 2, 3, 4])  # 2 B 1 H W
        out_x1 = x1 * spatial_weights[0]
        out_x2 = x2 * spatial_weights[1]

        return out_x1, out_x2


class TwoStageAttentionModule(nn.Layer):
    def __init__(self, dim, beta=1, lambda_c=.6, lambda_s=.4):
        super(TwoStageAttentionModule, self).__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.channel_weights = DualAsymmetricChannelAttentionModule(dim=dim, beta=beta)
        self.spatial_weights = DualAsymmetricSpatialAttentionModule(dim=dim, beta=2)
        self.channel_emb = ChannelEmbed(in_channels=dim * 2, out_channels=dim, reduction=beta,
                                        norm_layer=nn.BatchNorm2D)
        self.conv_after_fusion = nn.Conv2D(2 * dim, dim, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2)
        self.gfm_op = GatedFusionMoudle(dim=dim)
        self.gfm_sar = GatedFusionMoudle(dim=dim)
        self.gfm = GatedFusionMoudle(dim=dim)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        cx1, cx2 = self.channel_weights(x1, x2)
        sx1, sx2 = self.spatial_weights(x1, x2)

        # TSAM v2
        out_x1 = self.gfm_op(cx1, sx1)
        out_x2 = self.gfm_sar(cx2, sx2)
        merge = self.gfm(out_x1, out_x2)

        return merge