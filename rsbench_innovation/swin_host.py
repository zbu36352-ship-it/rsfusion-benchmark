"""Expose the pretrained Swin-T host through the innovation BCHW stage API."""
from torch import nn

from rsbench_mechanism_v2.backbone import HostEncoder, bchw, bhwc
from rsbench_mechanism.backbone import state_hash

WIDTHS = (96, 192, 384, 768)
PROTOCOL = 'INNOVATION_SWIN_T_FPN64_HOSTWIDTH_CSE_V1'
COHORT = 'POTSDAM_AAMANTE_SWIN_T_BATCH16_V1'
WHU_COHORT = 'WHU_RGB_SAR_SWIN_T_EFFECTIVE_BATCH16_V1'
CFFORMER_FP32 = 'CFFORMER_FCM_FFM_FP32_CONTINUATION_V1'
METHODS = ('concat', 'sagate', 'cfformer', 'sigma', 'mambadiffusion')
SEEDS = (100, 101, 102, 103, 104)


class Stage(nn.Module):
    def __init__(self, blocks, downsample):
        super().__init__()
        self.blocks = blocks
        self.downsample = downsample

    def forward(self, x):
        x = bhwc(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return bchw(self.blocks(x))


class Branch(nn.Module):
    def __init__(self, channels, seed, pretrained, diagnostic):
        super().__init__()
        host = HostEncoder('swin_t', channels, seed, pretrained, diagnostic)
        self.stem = nn.Sequential(host.stem, ToChannelsFirst())
        self.stages = nn.ModuleList(
            Stage(blocks, host.downsamples[i - 1] if i else None)
            for i, blocks in enumerate(host.stages)
        )


class ToChannelsFirst(nn.Module):
    def forward(self, x):
        return bchw(x)


class SwinEncoderPair(nn.Module):
    name = 'swin_t'

    def __init__(self, seed, pretrained, diagnostic):
        super().__init__()
        self.opt = Branch(3, seed, pretrained, diagnostic)
        self.sar = Branch(1, seed, pretrained, diagnostic)
        self.initial_hashes = {'opt': state_hash(self.opt), 'sar': state_hash(self.sar)}
