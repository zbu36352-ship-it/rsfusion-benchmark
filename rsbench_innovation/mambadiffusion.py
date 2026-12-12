"""Pinned MambaDiffusion DCF/DS-S4 fusion transfer, not diffusion segmentation."""
import ast,functools,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
from typing import Any,Callable,Optional
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from rsbench_mechanism.dependencies import activate_project_dependencies
activate_project_dependencies()
from einops import repeat,rearrange
from timm.layers import DropPath,trunc_normal_

ROOT=Path(__file__).resolve().parents[1]
WIDTHS=(64,128,256,512)
SOURCE_COMMIT='fedb019149e95d5103eab6f3e1feec120e2c79f3'

def _declarations(path,names,env):
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('MambaDiffusion source declarations missing')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)

@functools.lru_cache(None)
def mambadiffusion_source():
    base=ROOT/'third_party_innovation/mambadiffusion'
    manifest=json.loads((base/'source_identity.json').read_text())
    if manifest['commit']!=SOURCE_COMMIT:raise RuntimeError('Unexpected MambaDiffusion revision')
    # Expected file hashes are pinned in the importing module as well as manifest.
    for name,expected in SOURCE_HASHES.items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('MambaDiffusion source SHA mismatch: '+name)
    from rsbench_mechanism.dependencies import activate_project_dependencies
    activate_project_dependencies()
    import selective_scan_cuda_core
    env=dict(torch=torch,nn=nn,F=F,math=math,partial=functools.partial,Any=Any,Optional=Optional,Callable=Callable,
        repeat=repeat,rearrange=rearrange,DropPath=DropPath,trunc_normal_=trunc_normal_,selective_scan_cuda_core=selective_scan_cuda_core)
    _declarations(base/'mmseg/models/backbones/csms6s.py',{'CrossScan','CrossMerge','CrossScan_Ab_1direction','CrossMerge_Ab_1direction',
        'CrossScan_Ab_2direction','CrossMerge_Ab_2direction','SelectiveScanCore'},env)
    # Same serial recurrence, explicitly FP32 core backend instead of Oflex.
    env.update(SelectiveScanOflex=env['SelectiveScanCore'],SelectiveScanMamba=env['SelectiveScanCore'],
        CrossScanTriton=env['CrossScan'],CrossMergeTriton=env['CrossMerge'],CrossScanTriton1b1=env['CrossScan'],
        CrossScanTritonF=env['CrossScan'],CrossMergeTritonF=env['CrossMerge'],CrossScanTriton1b1F=env['CrossScan'])
    env['getCSM']=lambda directions:(env[f'CrossScan_Ab_{directions}direction'],env[f'CrossMerge_Ab_{directions}direction'])
    _declarations(base/'mmseg/models/backbones/fuse_mamba.py',{'Linear2d','LayerNorm2d','Permute','Mlp','gMlp','SoftmaxSpatial',
        'mamba_init','SS2Dv0','SS2Dv2','SS2Dv3','FusionSS2D','FusionSS2Dv2','SS2D','FusionVSSBlock','FusionVSSBlockv2'},env)
    return SimpleNamespace(**env,manifest=manifest)

class MambaDiffusionInnovation(nn.Module):
    def __init__(self,classes,options,widths=WIDTHS):
        super().__init__();src=mambadiffusion_source()
        self.dcf=nn.ModuleList();self.ds_s4=nn.ModuleList()
        depths1=(2,2,2,2);depths2=(2,2,4,2)
        # Released VSSM slices its host-depth schedule for fusion blocks too.
        dpr=torch.linspace(0,.6,21).tolist()
        for i,c in enumerate(widths):
            common=dict(hidden_dim=c,ssm_d_state=1,ssm_ratio=2.,ssm_conv=3,ssm_conv_bias=False,mlp_ratio=4.,channel_first=False,use_checkpoint=False)
            self.dcf.append(nn.ModuleList(src.FusionVSSBlock(**common,forward_type='fusev1_v05_noz',drop_path=dpr[sum(depths1[:i])+j]) for j in range(depths1[i])))
            self.ds_s4.append(nn.ModuleList(src.FusionVSSBlockv2(**common,forward_type='fusev2_v05',drop_path=dpr[sum(depths2[:i])+j]) for j in range(depths2[i])))
        self.norm_opt=nn.ModuleList(nn.LayerNorm(c) for c in widths)
        self.norm_sar=nn.ModuleList(nn.LayerNorm(c) for c in widths)
        # Preserve released Linear/LN initialization without touching host/head.
        def initialize(m):
            if isinstance(m,nn.Linear):
                trunc_normal_(m.weight,std=.02)
                if m.bias is not None:nn.init.zeros_(m.bias)
            elif isinstance(m,nn.LayerNorm):nn.init.zeros_(m.bias);nn.init.ones_(m.weight)
        self.apply(initialize)
        # Released fusion blocks compute both outputs but discard the second.
        # Keep its arithmetic, freeze only the final projections without a loss path.
        self.unused_parameters=[]
        for stage in (*self.dcf,*self.ds_s4):
            for block in stage:
                for mixer in (block.m_a,block.m_b):mixer.out_proj_b.requires_grad_(False)
        self.regularizers={};self.training_auxiliaries={}
        self.metadata={'method':'MambaDiffusion-DCF-DSS4-dualR18-FPN64-transfer',
            'paper':'https://doi.org/10.1109/LGRS.2024.3476269','source_identity':src.manifest,
            'retained':['four-direction scans; forward two routes of own modality plus reverse two routes of counterpart condition delta/B/C; scan inputs remain own modality',
                'source FusionVSSBlock reciprocal DCF; source FusionVSSBlockv2 dual processing, first-stream z gating, sum and separate residual MLPs',
                'source stage feedback: original host feature plus updated pair; two separate LN outputs summed, not averaged',
                'source fusion depths2/2/2/2 then2/2/4/2; state1 ratio2 MLP4 auto dt_rank, SiLU DWConv3, source DropPath schedule'],
            'adapters':['source VMamba host widths128/256/512/1024 replaced by fixed R18 widths64/128/256/512; no extra pretrained encoder',
                'RGBN4+SAR1 source WHU inputs replaced by common RGB3+SAR1; same common normalization, crops and manifests',
                'core selective-scan FP32 recurrence replaces source Oflex; source torch CrossScan/Merge replace Triton indexing kernels',
                'nonreentrant activation recomputation for every fusion block; no microbatch splitting',
                'source diffusion denoiser/neck/aux classifier replaced by public FPN64 and common CE'],
            'excluded':['DDP diffusion mask embeddings, noise/time conditioning, iterative denoising, source deformable decoder and ordinary auxiliary0.4 CE'],
            'limitations':['full paper text not obtained; source-algebra audit plus official abstract, not full equation-by-equation paper verification',
                'removing diffusion means no claim of reproducing complete geometric-consistency or diffusion-generation contribution',
                'source m_a/m_b discard second output: keep all executed arithmetic but freeze unreachable out_proj_b parameters',
                'FP32 core is a mathematical backend adaptation; no original Oflex speed or numerical identity claim'],
            'scope':'source-pinned multimodal fusion mechanism transfer only; not full MambaDiffusion reproduction',
            'expected_scan_calls':72,'fp32_island':True}

    def forward_features(self,encoders,optical,sar):
        if optical.device.type!='cuda':raise RuntimeError('MambaDiffusion fusion requires CUDA core scan; no CPU approximation')
        self.regularizers={};self.training_auxiliaries={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        outputs=[]
        for sa,sb,dcf,ds,na,nb in zip(encoders.opt.stages,encoders.sar.stages,self.dcf,self.ds_s4,self.norm_opt,self.norm_sar):
            a,b=sa(a),sb(b);dtype=a.dtype
            with torch.autocast('cuda',enabled=False):
                oa,ob=a.float().permute(0,2,3,1).contiguous(),b.float().permute(0,2,3,1).contiguous()
                x,y=oa,ob
                for block in (*dcf,*ds):
                    x,y=checkpoint(block,(x,y),use_reentrant=False) if self.training and torch.is_grad_enabled() else block((x,y))
                aa,bb=oa+x,ob+y
                z=na(aa)+nb(bb)
                a,b=aa.permute(0,3,1,2).contiguous().to(dtype),bb.permute(0,3,1,2).contiguous().to(dtype)
                outputs.append(z.permute(0,3,1,2).contiguous().to(dtype))
        return outputs

# Filled with SHA256 values by the reviewed source installer.
SOURCE_HASHES={'mmseg/models/backbones/fuse_mamba.py': '314d45629473a176d2b4cf32161f4807dae9ccb6dbc233a713b1f37964a6e3af', 'mmseg/models/backbones/csms6s.py': '6c66f8591f772b99348cf00a1a3e083ee9a725b1a9dd1293bc886b2004e0ae96', 'configs/ddp_fuse-mamba_4x4_256x256_160k_whu-fianl.py': '12c106f08ae9bd3dbe5674df0e8de4cfb27129e9628c15e973b7f20e5331dc5a', 'README.md': '19c0428a3212c29a9cfadba76ca7540bee41e777ea411c057fdc203875bd8dfe', 'LICENSE': '98b89585ea28b480797870476cd82584425432d1badbe01ac2b9b9bc9cbc2a9b'}
