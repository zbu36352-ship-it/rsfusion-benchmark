"""Source-checked fusion innovations only; standard host blocks and FPN stay outside.

No author decoder, classifier, ordinary auxiliary head, or second encoder is
constructed. Stage fusion operators use the host widths directly. No channel expansion to
MiT/ConvNeXt widths is performed before fusion or encoder feedback.
"""
import json
import torch
from torch import nn
from rsbench_m.interaction import SOURCES,author_classes,checked_source,module_source
from rsbench_mechanism.stage import ChannelLayerNorm,asa_source
from rsbench_faithful_v2.esanet import esanet_classes,ESANET_COMMIT,VENDOR

HOST_WIDTHS=(64,128,256,512)


def records(*keys):
    manifest=json.loads((SOURCES/'source_manifest.json').read_text())
    for key in keys:checked_source(key)
    return {key:manifest[key] for key in keys}


def options_size(options):
    options=dict(options or {})
    if set(options)-{'image_size'}:raise ValueError('Only image_size is implemented for fusion innovations')
    size=options.get('image_size',256)
    if isinstance(size,bool) or not isinstance(size,int) or size<64 or size%32:
        raise ValueError('image_size must be integer multiple32 >=64')
    return size


def guard(encoders,optical,sar,size,training):
    if getattr(encoders,'name',None) not in {'resnet18','swin_t'}:raise ValueError('Unsupported host')
    if optical.ndim!=4 or sar.ndim!=4 or optical.shape[1]!=3 or sar.shape[1]!=1:
        raise ValueError('Aligned BCHW RGB3/SAR1 required')
    if len(optical)!=len(sar) or optical.shape[-2:]!=(size,size) or sar.shape[-2:]!=(size,size):
        raise ValueError('Inputs must match registered image_size')
    if training and len(optical)<2:
        raise ValueError('Local training batch>=2 required by native fusion normalization')
    if encoders.name == 'swin_t':
        return
    for encoder in (encoders.opt,encoders.sar):
        if encoder.name!='resnet18' or len(encoder.stem)!=4 or len(encoder.stages)!=4:
            raise ValueError('Every standard ResNet18 stage must be retained')
        if encoder.stem[0].stride!=(2,2) or encoder.stem[3].stride!=2:
            raise ValueError('Standard stem sampling required')
        for i,stage in enumerate(encoder.stages):
            if len(stage)!=2 or stage[0].conv1.stride!=((1,1) if i==0 else (2,2)):
                raise ValueError('Standard BasicBlocks and strides required')


def bridge(a,b):
    return nn.Identity() if a==b else nn.Conv2d(a,b,1)


def common_metadata(name,preserved,omitted,changes,limits):
    return {'method':name,'scope':'innovative multimodal fusion transfer into standard dual ResNet18 + shared FPN64',
            'host_widths':list(HOST_WIDTHS),'fusion_interface_widths':list(HOST_WIDTHS),'host_strides':[4,8,16,32],
            'preserved_innovations':preserved,'omitted_nonfusion':omitted,
            'added_interfaces':changes,'incompatibilities':limits,
            'ordinary_author_heads_instantiated':False,'original_whole_model_equivalence':False,
            'fusion_pretrained':False,'published_accuracy_reproduced':False}


class _NativeStages(nn.Module):
    def _interfaces(self,widths):
        self.native_widths=tuple(widths)
        self.project_opt=nn.ModuleList(bridge(c,n) for c,n in zip(HOST_WIDTHS,widths))
        self.project_sar=nn.ModuleList(bridge(c,n) for c,n in zip(HOST_WIDTHS,widths))
        self.feedback_opt=nn.ModuleList(bridge(n,c) for n,c in zip(widths[:3],HOST_WIDTHS[:3]))
        self.feedback_sar=nn.ModuleList(bridge(n,c) for n,c in zip(widths[:3],HOST_WIDTHS[:3]))
        self.readout_project=nn.ModuleList(bridge(n,c) for n,c in zip(widths,HOST_WIDTHS))
        self.norm_opt=nn.ModuleList(ChannelLayerNorm(c) for c in widths)
        self.norm_sar=nn.ModuleList(ChannelLayerNorm(c) for c in widths)
        self.regularizers={}

    def _feedback(self,index,a,b,z):
        if index<3:a,b=self.feedback_opt[index](a),self.feedback_sar[index](b)
        return a,b,self.readout_project[index](z)

    def forward_features(self,encoders,optical,sar):
        guard(encoders,optical,sar,self.image_size,self.training)
        self.regularizers={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        features=[]
        for i in range(4):
            a,b=encoders.opt.stages[i](a),encoders.sar.stages[i](b)
            a,b,z=self.interact(i,a,b)
            features.append(z)
        return features


class CMXInnovation(_NativeStages):
    def __init__(self,classes,options=None):
        super().__init__();self.image_size=options_size(options)
        source=module_source('cmx')
        self._interfaces(HOST_WIDTHS);self.native_heads=(1,2,4,8)
        self.rectify=nn.ModuleList(source.FeatureRectifyModule(c,reduction=1,lambda_c=.5,lambda_s=.5) for c in self.native_widths)
        self.fuse=nn.ModuleList(source.FeatureFusionModule(c,reduction=1,num_heads=h,norm_layer=nn.BatchNorm2d)
                               for c,h in zip(self.native_widths,self.native_heads))
        from timm.models.layers import trunc_normal_
        encoder=author_classes('cmx/models/encoders/dual_segformer.py',['RGBXTransformer'],
                               {'trunc_normal_':trunc_normal_}).RGBXTransformer
        for modules in (self.rectify,self.fuse,self.norm_opt,self.norm_sar):
            modules.apply(lambda m:encoder._init_weights(None,m))
        self.metadata=common_metadata('CMX',
            ['four independent LN -> FRM -> FFM stages','FRM corrected dual-stream feedback',
             'FFM K^T V channel-context cross-modal readout; original residuals and ChannelEmbed',
             'host fusion widths64/128/256/512; heads1/2/4/8 preserve64 channels per head'],
            ['MiT encoder','ordinary MLP Decoder and prediction layers'],
            ['stage3 width256 and four heads replace native320/five heads; identity channel interfaces'],
            ['ResNet features differ from MiT features; this is a host-width fusion adaptation'])
        self.metadata['source_identity']=records('cmx/models/net_utils.py','cmx/models/encoders/dual_segformer.py')

    def interact(self,i,a,b):
        a,b=self.norm_opt[i](self.project_opt[i](a)),self.norm_sar[i](self.project_sar[i](b))
        a,b=self.rectify[i](a,b)
        return self._feedback(i,a,b,self.fuse[i](a,b))


class ASAInnovation(_NativeStages):
    def __init__(self,classes,options=None):
        super().__init__();self.image_size=options_size(options)
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.drop import build_dropout
        source=author_classes('asanet/src/layers.py',['SFM','MLP','CFM'],
                              {'ConvModule':ConvModule,'build_dropout':build_dropout})
        self._interfaces(HOST_WIDTHS)
        self.rectify=nn.ModuleList(source.SFM(c,reduction=16) for c in self.native_widths)
        self.fuse=nn.ModuleList(source.CFM(c,reduction=16,drop=0.) for c in self.native_widths)
        self.metadata=common_metadata('ASANet',
            ['four SFM -> independent LN -> CFM stages','normalized SFM-updated dual-stream feedback',
             'shared difference/GMP semantic focusing with own-feature residual',
             'CFM channel/spatial selection and source softmax(dim=1)'],
            ['ConvNeXtV2 encoder','ordinary UPer decoder and FCN auxiliary prediction head'],
            ['SFM/CFM constructed directly at64/128/256/512; identity channel interfaces'],
            ['host features do not recreate ConvNeXt or GRN','source global pooled normalization requires local batch>=2'])
        self.metadata['source_identity']=records('asanet/src/layers.py','asanet/src/asanet.py')

    def interact(self,i,a,b):
        a,b=self.rectify[i](self.project_opt[i](a),self.project_sar[i](b))
        a,b=self.norm_opt[i](a),self.norm_sar[i](b)
        return self._feedback(i,a,b,self.fuse[i](a,b))


class PADInnovation(_NativeStages):
    def __init__(self,classes,options=None):
        super().__init__();self.image_size=options_size(options)
        source=module_source('pad');self._interfaces(HOST_WIDTHS)
        self.fuse=nn.ModuleList(source.PAD_module(c,penalty_weight=.1) for c in self.native_widths)
        self.metadata=common_metadata('PAD',
            ['four SCF with both residuals and rfft2/fftshift -> ASF/PSC -> ifftshift/irfft2',
             'independent projected stage-output LN; normalized streams continue encoding',
             'source amplitude penalty0.1meanMSE at each stage summed once; fusion output does not feed encoder'],
            ['ConvNeXtV2 encoder','ordinary UPer decoder and FCN auxiliary segmentation head'],
            ['SCF/ASF/PSC constructed directly at64/128/256/512; identity channel interfaces',
             'entire Fourier block explicitly FP32'],
            ['host features do not reproduce native ConvNeXt representations or pretraining',
             'Fourier feature phase is not SAR SLC phase or geometric registration',
             'release-stage-sum amplitude loss differs from published weighted Frobenius formula'])
        self.metadata['source_identity']=records('pad/src/PAD_module.py','pad/src/PAD_penalty.py','pad/src/base_segmentor.py')
        self.metadata['regularizer_policy']='release_stage_sum; internal0.1 exactly once; no ordinary auxiliary CE'

    def interact(self,i,a,b):
        a,b=self.norm_opt[i](self.project_opt[i](a)),self.norm_sar[i](self.project_sar[i](b))
        with torch.autocast(a.device.type,enabled=False):
            z=self.fuse[i](a.float(),b.float())
            self.regularizers['amplitude_stage'+str(i)]=self.fuse[i].penalty_loss
        return self._feedback(i,a,b,z.to(a.dtype))


class ESAInnovation(nn.Module):
    def __init__(self,classes,options=None):
        super().__init__();self.image_size=options_size(options)
        # Compile only the two SE fusion classes, never context/decoder classes.
        utils=esanet_classes('model_utils.py',['SqueezeAndExcitation'])
        source=esanet_classes('rgb_depth_fusion.py',['SqueezeAndExciteFusionAdd'],
                               {'SqueezeAndExcitation':utils.SqueezeAndExcitation})
        self.fusions=nn.ModuleList(source.SqueezeAndExciteFusionAdd(c) for c in (64,64,128,256,512))
        self.regularizers={}
        self.metadata=common_metadata('ESANet-SE',
            ['five independent per-modality SE-add operations at prepool stem and four stages',
             'optical-only fusion feedback; SAR continues its own unchanged encoding'],
            ['native efficient encoder substitutions','ordinary PPM/NBt1D decoder/learned upsamplers and side prediction heads'],
            ['same SE equation applied to standardR18 stage widths64/64/128/256/512; no channel adapter needed'],
            ['SAR is not depth geometry','original whole-system efficiency and RGB-D pretraining are not inherited'])
        self.metadata['source_identity']={'repository':'TUI-NICR/ESANet','commit':ESANET_COMMIT,
                                          'manifest':str(VENDOR/'source_manifest.json')}
        self.metadata['fusion_locations']=['prepool_stem','layer1','layer2','layer3','layer4']

    def forward_features(self,encoders,optical,sar):
        guard(encoders,optical,sar,self.image_size,self.training);self.regularizers={}
        left,right=encoders.opt,encoders.sar
        a=left.stem[2](left.stem[1](left.stem[0](optical)))
        b=right.stem[2](right.stem[1](right.stem[0](sar)))
        a=self.fusions[0](a,b)
        a,b=left.stem[3](a),right.stem[3](b)
        result=[]
        for i in range(4):
            a,b=left.stages[i](a),right.stages[i](b)
            a=self.fusions[i+1](a,b);result.append(a)
        return result


class SAGateInnovation(nn.Module):
    def __init__(self,classes,options=None,widths=HOST_WIDTHS):
        super().__init__();self.image_size=options_size(options)
        source=author_classes('sa_gate/model/SA-Gate.nyu/net_util.py',['FilterLayer','FSP','SAGate'])
        self.gates=nn.ModuleList(source.SAGate(c,c,reduction=16) for c in widths)
        self.regularizers={}
        self.metadata=common_metadata('SA-Gate',
            ['four native FSP separation and modality-softmax aggregation gates',
             'weights computed from recalibrated pair applied to original pair',
             'both streams updated by ReLU((own+merge)/2) and passed to next encoder stage'],
            ['native ResNet101/deep-stem/OS16 encoder','ordinary DeepLabV3+ ASPP decoder and auxiliary classifier'],
            ['source gate algebra applied to standardR18 stage widths64/128/256/512',
             'all four merge maps read by the common FPN64 rather than source low/top Head'],
            ['OS32 standardR18 does not preserve native atrous receptive fields',
             'SAR1 is not HHA','different stage widths make native R101 gate checkpoints incompatible'])
        self.metadata['source_identity']=records('sa_gate/model/SA-Gate.nyu/net_util.py')

    def forward_features(self,encoders,optical,sar):
        guard(encoders,optical,sar,self.image_size,self.training);self.regularizers={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        result=[]
        for i in range(4):
            a,b=encoders.opt.stages[i](a),encoders.sar.stages[i](b)
            (a,b),z=self.gates[i]([a,b]);result.append(z)
        return result


