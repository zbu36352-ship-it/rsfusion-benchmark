"""MFT auxiliary-query transfer, PATCH CLASSIFICATION only.

Source MFT channel-tokenization notebook architecture; no fake dense broadcast.
Common host replaces HSI/aux stems. Projections and CLS readout are charged.
"""
import torch
from torch import nn
from rsbench_m.pyramid import mft_source, _source


class MFTQuerySchedule(nn.Module):
    task='patch_classification'
    def __init__(self,widths,cfg=None):
        super().__init__()
        cfg=dict(cfg or {})
        if cfg.get('task','patch_classification')!='patch_classification':
            raise ValueError('MFT-QueryDense is not designed/validated; no dense broadcast permitted')
        if len(widths)!=4:
            raise ValueError('Four host scales required')
        _source('mft','Model/MFT.ipynb') # check pinned notebook every construction
        native=mft_source()
        self.optical_project=nn.Conv2d(widths[-1],64,1)
        self.sar_project=nn.Conv2d(widths[-1],64,1)
        self.token_wA=nn.Parameter(torch.empty(1,4,64))
        self.token_wV=nn.Parameter(torch.empty(1,64,64))
        self.token_wA_L=nn.Parameter(torch.empty(1,1,64))
        self.token_wV_L=nn.Parameter(torch.empty(1,64,64))
        for p in (self.token_wA,self.token_wV,self.token_wA_L,self.token_wV_L):
            nn.init.xavier_normal_(p)
        self.position_embeddings=nn.Parameter(torch.randn(1,5,64))
        self.dropout=nn.Dropout(.1)
        self.ca=native.TransformerEncoder(64)
        self.cls_project=nn.Linear(64,widths[-1])
        self.regularizers={}
        self._classification_vector=None
        self.manifest={'identity':'MFT-QueryPatch-host-adaptation','adaptation_grade':'C',
          'task':'patch_classification','source':'third_party_m/pyramid/mft/Model/MFT.ipynb (SHA checked)',
          'preserved':['learned optical4token softmax aggregation','auxiliary1CLS learned aggregation',
             'original unusual per-head projection: head_dim->64 for each of8heads',
             'two original TransformerEncoder blocks and original broadcast residuals','5token position embedding'],
          'changes':['HSI Conv3D/HetConv and auxiliary stem removed','common host C4 features projected to64 separately',
             '64D CLS projected toC4 before common classifier','host patch labels required, not original HSI11x11 task'],
          'dense_eligible':False,'extra_external_encoder':False}
    def reset(self):
        self.regularizers={}
        self._classification_vector=None
    def set_inputs(self,opt,sar):pass
    def before_stage(self,stage,a,b):return a,b
    def after_attention(self,stage,local,global_index,a,b):return a,b
    def after_mlp(self,stage,local,global_index,a,b):return a,b
    def after_stage(self,stage,a,b):return a,b,None
    @staticmethod
    def _tokenize(x,wa,wv):
        x=x.flatten(2).transpose(1,2)
        A=torch.einsum('bij,bjk->bik',x,wa.expand(x.shape[0],-1,-1).transpose(-1,-2)).transpose(-1,-2).softmax(-1)
        V=torch.einsum('bij,bjk->bik',x,wv.expand(x.shape[0],-1,-1))
        return torch.einsum('bij,bjk->bik',A,V)
    def classification_readout(self,opt_features,sar_features):
        a=self.optical_project(opt_features[-1]);b=self.sar_project(sar_features[-1])
        opt=self._tokenize(a,self.token_wA,self.token_wV)
        aux=self._tokenize(b,self.token_wA_L,self.token_wV_L)
        embeddings=self.dropout(torch.cat([aux,opt],1)+self.position_embeddings)
        return self.cls_project(self.ca(embeddings))
    def readout(self,opt_features,sar_features,z_features):
        # Host features are passed through for the common model interface only.
        # A separate CLS vector is consumed by the PATCH classifier, never broadcast.
        self._classification_vector=self.classification_readout(opt_features,sar_features)
        return opt_features
    def classification_readout_from_features(self,features):
        if self._classification_vector is None:
            raise RuntimeError('MFT patch readout must run before classification')
        vector=self._classification_vector
        self._classification_vector=None
        return vector


def build_query(method,widths,cfg=None):
    if method.lower() in {'mft','mft_query','mft_query_patch','mft-querypatch'}:
        return MFTQuerySchedule(widths,cfg)
    if method.lower() in {'mft_query_dense','mft-querydense'}:
        raise ValueError('MFT-QueryDense requires new injection and matched no-attention controls; not implemented')
    return None
