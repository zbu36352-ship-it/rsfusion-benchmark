"""Four-stage concat+1x1 baseline in the exact innovation protocol."""
import torch
from torch import nn
class ConcatInnovationBaseline(nn.Module):
    def __init__(self,classes,options,widths=(64,128,256,512)):
        super().__init__()
        if set(options)!={'image_size'}:raise ValueError('Only registered image_size')
        self.project=nn.ModuleList(nn.Conv2d(2*c,c,1) for c in widths)
        self.regularizers={}
        self.metadata={'method':'four-stage concat+1x1 baseline',
            'fusion_stages':[0,1,2,3],'feedback':False,
            'scope':'standard dual R18 + four-scale feature concat + same FPN64',
            'difference_from_legacy':'legacy Layer3 concat plus Add elsewhere; not that baseline',
            'ordinary_author_heads_instantiated':False,'fusion_specific_loss':None}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        out=[]
        for sa,sb,project in zip(encoders.opt.stages,encoders.sar.stages,self.project):
            a,b=sa(a),sb(b);out.append(project(torch.cat([a,b],1)))
        return out
