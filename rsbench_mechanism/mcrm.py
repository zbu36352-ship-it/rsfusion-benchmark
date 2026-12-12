"""MoBa released-code MCRC/MCRM training package on the common host.

Exact author local corruption and hard-pixel selection/criterion. Two common
FPN64 auxiliary heads replace native single-scale AuxHead: declared adaptation.
Only this training supplement computes auxiliary heads; inference skips them.
"""
import ast
import math
import random
import torch
from torch import nn
from rsbench_m.specialized import SOURCES,source_integrity,load_exact_component


def mask_source():
    identity=source_integrity('mobanet')
    if identity['failures']:raise RuntimeError('MoBa pinned source SHA mismatch')
    path=SOURCES/'mobanet/Model/models/ImageEncoder/vit/peft_modules.py'
    tree=ast.parse(path.read_text())
    names={'_normalize_range','_sample_block_hw','_apply_local_mask','apply_mcrc_mask'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise RuntimeError('Author mask functions changed')
    namespace=dict(torch=torch,math=math,random=random)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['apply_mcrc_mask'],identity


class MCRMSupplement(nn.Module):
    def __init__(self,widths,classes,head_factory,cfg=None):
        super().__init__();cfg=dict(cfg or {})
        allowed={'ratio','num_blocks','block_scale','aspect_ratio','aux_weight','strict_balanced_batch'}
        unknown=set(cfg)-allowed
        if unknown:raise ValueError('Unknown MCRM options: '+str(sorted(unknown)))
        self.strict_balanced_batch=bool(cfg.get('strict_balanced_batch',True))
        self.ratio=float(cfg.get('ratio',.25))
        self.num_blocks=int(cfg.get('num_blocks',1))
        self.block_scale=tuple(cfg.get('block_scale',(.1,.3)))
        self.aspect_ratio=tuple(cfg.get('aspect_ratio',(.5,2.)))
        self.aux_weight=float(cfg.get('aux_weight',.01))
        if not 0<=self.ratio<=1 or self.num_blocks<1 or self.aux_weight<0:
            raise ValueError('Invalid MCRM ratio/block count/weight')
        for pair,name in ((self.block_scale,'block_scale'),(self.aspect_ratio,'aspect_ratio')):
            if len(pair)!=2 or min(pair)<=0 or pair[0]>pair[1]:raise ValueError('Invalid MCRM '+name)
        if max(self.block_scale)>1:raise ValueError('Mask scale cannot exceed image area')
        self._mask,self.source=mask_source()
        Criterion=load_exact_component('mobanet','CrossEntropy2d_ignore')
        self.criterion=Criterion(ignore_label=255)
        self.opt_head=head_factory(widths,classes)
        self.sar_head=head_factory(widths,classes)
        self._aux_logits=None
        self.manifest={'identity':'MoBa-MCRM-commonFPN-training-supplement','source':self.source,
          'ratio':self.ratio,'num_blocks':self.num_blocks,'block_scale':list(self.block_scale),
          'aspect_ratio':list(self.aspect_ratio),'aux_weight':self.aux_weight,
          'preserved':['author balanced selected-batch local zero masks','floor(batch*ratio) selected samples',
            'hard labels are main argmax errors only','source valid-empty differentiablezero CE',
            'weight times sum of two modality auxiliary CE'],
          'changes':['two native single-scale AuxHeads replaced by common four-scale FPN64 heads',
            'common optical3/SAR1 independently encoded host replaces shared DINOv2'],
          'defaults_source':'Model/cfg.py ratio.25; not Net getattr fallback.5',
          'strict_balanced_batch':self.strict_balanced_batch,
          'minimum_selected_samples':2 if self.strict_balanced_batch else None,
          'class_weights':'uniform commonCE protocol','mask_domain':'normalized inputs zeroed',
          'inference_auxiliary_heads':False}
    def reset(self):self._aux_logits=None
    def preprocess_inputs(self,optical,sar):
        self.reset()
        if not self.training:return optical,sar
        selected=int(optical.shape[0]*self.ratio)
        if self.strict_balanced_batch and selected<2:
            raise ValueError('MCRM training requires floor(microbatch*ratio)>=2 so both modalities are masked; use matched microbatch protocol')
        # Author masks in place. Cloning retains autograd and protects caller data.
        return self._mask(optical.clone(),sar.clone(),ratio=self.ratio,num_blocks=self.num_blocks,
                          block_scale=self.block_scale,aspect_ratio=self.aspect_ratio)
    def cache_auxiliary(self,opt_features,sar_features,size):
        if not self.training:
            self._aux_logits=None
            return
        if len(opt_features)!=4 or len(sar_features)!=4:raise ValueError('MCRM needs four unfused host scales per modality')
        self._aux_logits=(self.opt_head(opt_features,size),self.sar_head(sar_features,size))
    @staticmethod
    def hard_labels(main_logits,target):
        if main_logits.ndim!=4 or target.shape!=main_logits.argmax(1).shape:
            raise ValueError('MCRM requires dense segmentation logits/labels')
        hard=target.clone()
        hard[main_logits.argmax(dim=1)==target]=255
        return hard
    def loss(self,main_logits,target):
        if not self.training:return main_logits.sum()*0
        if self._aux_logits is None:raise RuntimeError('MCRM training requires cached modality auxiliary logits')
        hard=self.hard_labels(main_logits,target)
        a,b=self._aux_logits
        # Keep cache until next forward so one objective can be inspected twice.
        return self.aux_weight*(self.criterion(a,hard)+self.criterion(b,hard))
