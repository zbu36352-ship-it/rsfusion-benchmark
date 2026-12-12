import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights
from .fusion import Fusion

WIDTHS = (64, 128, 256, 512)


class Encoder(nn.Module):
    def __init__(self, channels, pretrained, seed):
        super().__init__()
        # Same initial encoder state for every fusion method, independent of its RNG use.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            if channels != 3:
                conv = nn.Conv2d(channels, 64, 7, 2, 3, bias=False)
                with torch.no_grad():
                    conv.weight.copy_(net.conv1.weight.mean(1, keepdim=True).repeat(1, channels, 1, 1) * 3 / channels)
                net.conv1 = conv
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])


class FPNHead(nn.Module):
    """Common light head; GroupNorm allows small batches without changing paper modules."""
    def __init__(self, classes, width=64, in_channels=WIDTHS):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in in_channels])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.ReLU()) for _ in in_channels])
        self.predict = nn.Conv2d(width * 4, classes, 1)

    def forward(self, features, size):
        levels = [layer(x) for layer, x in zip(self.lateral, features)]
        for i in (2, 1, 0):
            levels[i] = levels[i] + F.interpolate(levels[i + 1], size=levels[i].shape[-2:], mode='bilinear', align_corners=False)
        output = [F.interpolate(layer(x), size=levels[0].shape[-2:], mode='bilinear', align_corners=False) for layer, x in zip(self.smooth, levels)]
        return F.interpolate(self.predict(torch.cat(output, 1)), size=size, mode='bilinear', align_corners=False)


class BenchmarkModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.method = cfg['method']
        self.active = cfg.get('fusion_stages', [2])
        if not self.active or any(i not in range(4) for i in self.active) or len(set(self.active)) != len(self.active):
            raise ValueError('fusion_stages must be distinct indices in 0..3')
        seed = cfg.get('init_seed', 2026)
        pretrained = cfg.get('pretrained', True)
        opt_ch, sar_ch = cfg['opt_channels'], cfg['sar_channels']
        if self.method in {'rgb', 'sar', 'early_concat'}:
            channels = opt_ch if self.method == 'rgb' else sar_ch if self.method == 'sar' else opt_ch + sar_ch
            self.encoder = Encoder(channels, pretrained, seed)
        else:
            self.opt_encoder = Encoder(opt_ch, pretrained, seed)
            self.sar_encoder = Encoder(sar_ch, pretrained, seed + 1)
            if self.method != 'late_logits':
                self.fusions = nn.ModuleDict({str(i): Fusion(self.method, WIDTHS[i]) for i in self.active})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2)
            self.head = FPNHead(cfg['classes'])
        if self.method == 'late_logits':
            import copy
            self.sar_head = copy.deepcopy(self.head)
        self.aux_loss = None

    def forward(self, opt, sar):
        size = opt.shape[-2:]
        self.aux_loss = opt.new_zeros(())
        if hasattr(self, 'encoder'):
            x = opt if self.method == 'rgb' else sar if self.method == 'sar' else torch.cat([opt, sar], 1)
            x = self.encoder.stem(x)
            features = []
            for stage in self.encoder.stages:
                x = stage(x)
                features.append(x)
            return self.head(features, size)
        a, b = self.opt_encoder.stem(opt), self.sar_encoder.stem(sar)
        fused, opt_features, sar_features = [], [], []
        for i, (sa, sb) in enumerate(zip(self.opt_encoder.stages, self.sar_encoder.stages)):
            a, b = sa(a), sb(b)
            opt_features.append(a)
            sar_features.append(b)
            if self.method == 'late_logits':
                continue
            if i in self.active:
                aa, bb, z = self.fusions[str(i)](a, b)
                self.aux_loss = self.aux_loss + self.fusions[str(i)].aux_loss
                if self.cfg.get('feedback', False):
                    a, b = aa, bb
            else:
                z = a + b  # identical fixed reference fusion at non-selected scales
            fused.append(z)
        if self.method == 'late_logits':
            return (self.head(opt_features, size) + self.sar_head(sar_features, size)) / 2
        return self.head(fused, size)
