"""Paper-guided corrections to the source-pinned M2-DINO transfer.

Reference: supplied author PDF, III-B2 p5 (spatial expert) and III-C
Eq4--6 p6 (GLM). The paper leaves internal-router layer sizes and GN group
count unspecified. This implementation declares a tokenwise rank->rank/4->3
ReLU router with dense softmax, and eight GN groups (one for small test widths).
These choices must not be presented as recovered author implementation details.
"""
import torch
from torch import nn
from torch.nn import functional as F

PAPER_REVISION='PAPER_SPATIAL_GLM_V1'


class PaperSpatialRoutes(nn.Module):
    """Parallel depthwise dilation1/3/5 with input-conditioned internal routing."""
    def __init__(self,rank):
        super().__init__()
        self.branches=nn.ModuleList(nn.Conv2d(rank,rank,3,padding=d,dilation=d,
            groups=rank,bias=False) for d in (1,3,5))
        self.router=nn.Sequential(nn.Linear(rank,max(1,rank//4)),nn.ReLU(),nn.Linear(max(1,rank//4),3))

    def routing_weights(self,x):
        return F.softmax(self.router(x.permute(0,2,3,1)),dim=-1).permute(0,3,1,2)

    def forward(self,x):
        weights=self.routing_weights(x)
        a,b,c=[branch(x) for branch in self.branches]
        return weights[:,0:1]*a+weights[:,1:2]*b+weights[:,2:3]*c


class PaperSpatialExpert(nn.Sequential):
    """Keep source H-M3E's down/map/up interface and zero output initialization."""
    def __init__(self,dim,rank):
        super().__init__(nn.Linear(dim,rank,bias=False),PaperSpatialRoutes(rank),nn.Linear(rank,dim,bias=False))
        nn.init.zeros_(self[-1].weight)


class PaperGatedLateralModule(nn.Module):
    """Paper Eq4--6: preprocess both streams, then two independent sigmoid gates."""
    def __init__(self,in_channels,out_channels):
        super().__init__()
        groups=8 if out_channels>=32 and out_channels%8==0 else 1
        self.lateral_conv=nn.Conv2d(in_channels,out_channels,1)
        self.lateral_norm=nn.GroupNorm(groups,out_channels)
        self.topdown_norm=nn.GroupNorm(groups,out_channels)
        self.gate=nn.Sequential(nn.Conv2d(2*out_channels,out_channels,3,padding=1),
            nn.GroupNorm(groups,out_channels),nn.ReLU(),nn.Conv2d(out_channels,2,1),nn.Sigmoid())

    def forward(self,lateral_feat,upsampled_feat):
        if lateral_feat.shape[-2:]!=upsampled_feat.shape[-2:]:
            upsampled_feat=F.interpolate(upsampled_feat,size=lateral_feat.shape[-2:],mode='bilinear',align_corners=False)
        lat=F.relu(self.lateral_norm(self.lateral_conv(lateral_feat)))
        td=F.relu(self.topdown_norm(upsampled_feat))
        weights=self.gate(torch.cat([lat,td],dim=1))
        return lat*weights[:,0:1]+td*weights[:,1:2]
