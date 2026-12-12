"""Four-stage SA-Gate/BMP plus original DeepLabV3+ head on standard R18.

The native gate and head AST bodies are executed unchanged after source hash
checks. Explicit adapters bridge stage64/512 to original head256/2048, and
OS32 to OS16; the host stride/deep-stem/HHA differences stay declared.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.interaction import author_classes, checked_source
from .esanet import validate_fusion_options,validate_pair,configure_checkpoint,load_adapted_checkpoint

GATE_KEY='sa_gate/model/SA-Gate.nyu/net_util.py'
HEAD_KEY='sa_gate/model/SA-Gate.nyu/network.py'
INIT_KEY='sa_gate/furnace/utils/init_func.py'


def sagate_source():
    # No ResNet101 allocation or copied implementation: author function/class
    # ASTs are selected; all executed operator statements remain unchanged.
    gate=author_classes(GATE_KEY,['FilterLayer','FSP','SAGate'])
    head=author_classes(HEAD_KEY,['_FCNHead','ASPP','Head'])
    init=author_classes(INIT_KEY,['__init_weight','init_weight'],
                        namespace={'Conv2_5D_Depth':(),'Malleable_Conv2_5D_Depth':()})
    return gate,head,init


class SAGateFaithful(nn.Module):
    def __init__(self,classes,cfg=None):
        super().__init__()
        cfg,self.image_size=validate_fusion_options(cfg)
        gate,native,initializers=sagate_source()
        self.gates=nn.ModuleList([gate.SAGate(c,c,reduction=16) for c in (64,128,256,512)])
        self.low_project=nn.Conv2d(64,256,1)
        self.top_project=nn.Conv2d(512,2048,1)
        # A real synchronization-capable class. In a single process the
        # normalization statistics are local, as explicitly reported below.
        self.head=native.Head(int(classes),norm_act=nn.SyncBatchNorm,bn_momentum=.1)
        initializers.init_weight(self.head,nn.init.kaiming_normal_,nn.SyncBatchNorm,
                                 1e-5,.1,mode='fan_in',nonlinearity='relu')
        self.auxiliary_logits={}
        self.auxiliary_weights={'aux':.2}
        self.auxiliary_align_corners=True
        self.metadata={
            'identity':'SA-Gate_complete_fusion_standard_R18',
            'source':{'gate':str(checked_source(GATE_KEY)),
                      'head':str(checked_source(HEAD_KEY)),
                      'initialization':str(checked_source(INIT_KEY))},
            'preserved':['four native FSP+spatial gates; M weights original streams',
                         'both independent updated streams ReLU((stream+M)/2) continue encoding',
                         'native Head reads first and final M only',
                         'native ASPP rates6/12/18 plus global branch, LeakyReLU/dropout',
                         'native low256->48,304channel concat, two3x3 refinements and classifier',
                         'native FCN auxiliary classifier with weight0.2',
                         'native align_corners=True head/final interpolation'],
            'host_widths':[64,128,256,512],'host_strides':[4,8,16,32],
            'adaptations':['low M1 new1x1 projection64->256',
                           'M4 explicit bilinear align_corners=True upsampleOS32->16',
                           'M4 new1x1 projection512->2048 before original Head',
                           'torch.nn.SyncBatchNorm for native sync-normalization role; host BatchNorm unchanged'],
            'incompatibilities':['standard R18 BasicBlocks/7x7stem/OS32 replace R101 bottlenecks/3x3deepstem/OS16',
                                 'OS32->16 interpolation cannot restore native atrous encoder detail/receptive fields',
                                 'single-channel SAR is not geometric three-channel HHA',
                                 'single-process SyncBatchNorm uses local statistics; original multiGPU global batch differs',
                                 'native R101/deep-stem encoder and gate channel checkpoints are incompatible with R18'],
            'auxiliary_weights':{'aux':.2},'auxiliary_alignment':'bilinear align_corners=True to full target',
            'training_min_local_batch':2,'head_initialization':'native init_weight Kaiming fan_in relu; BN eps1e-5 momentum0.1',
            'new_projection_initialization':'PyTorch Conv2d default',
            'pretrained_fusion':False,'fusion_initialization':'native module initialization; scratch',
            'checkpoint_report':None,'scope':'complete fusion transfer with explicit interfaces, not native R101/HHA accuracy reproduction'}
        configure_checkpoint(self,cfg)

    def load_fusion_checkpoint(self,record):
        return load_adapted_checkpoint(self,record)

    def forward(self,encoders,optical,sar):
        self.auxiliary_logits={}
        validate_pair(encoders,optical,sar,self.image_size,self.training)
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        merges=[]
        for i in range(4):
            a,b=encoders.opt.stages[i](a),encoders.sar.stages[i](b)
            (a,b),z=self.gates[i]([a,b])
            merges.append(z)
        low=self.low_project(merges[0])
        high=self.top_project(F.interpolate(merges[3],size=(self.image_size//16,)*2,
                                           mode='bilinear',align_corners=True))
        pred,aux=self.head([low,high])
        if self.training:
            # Keep native coarse aux tensor. The shared objective must enlarge
            # logits to the full target with this author's align_corners=True.
            self.auxiliary_logits={'aux':aux}
        return F.interpolate(pred,size=optical.shape[-2:],mode='bilinear',align_corners=True)