"""Source-exact selective scan adapters; missing CUDA kernels fail closed.

No convolution or reference-loop substitute is used for benchmark construction.
The three adapters intentionally keep different parameter exchange rules.
"""
from __future__ import annotations
import ast
import functools
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
import torch
from torch import nn
from torch.nn import functional as F
from rsbench_m.specialized import SOURCES, source_integrity

ALIASES={'mcf_mamba':'mcf_mc_ss2d','mcf_mc_ss2d':'mcf_mc_ss2d',
         'msf_spatial':'msf_spatial','m3_crossscan':'m3_crossscan','m3_cross_scan':'m3_crossscan'}
SPECS={
 'mcf_mc_ss2d':dict(source='mcfmamba',kernel='selective_scan_cuda',deps=['torch','timm'],
   mechanism='eight routes: modality x row/column x forward/reverse; own delta/B/C; shared sum readout',
   feedback=False,grade='A',entry='models/utils/_mcfmamba/fuionmamba.py:MC_SS2D'),
 'msf_spatial':dict(source='msfmamba',kernel='selective_scan_cuda',deps=['torch','timm','einops'],
   mechanism='FSSBlock: one modality produces delta/B/C controlling the other modality; reciprocal updates',
   feedback=True,grade='C',entry='modules/Mamba_v3.py:FSSBlock'),
 'm3_crossscan':dict(source='m3amba',kernel='selective_scan_cuda_core',deps=['torch','timm','einops','triton'],
   mechanism='SS2D v2: mean of negative-exponential A; exchange B; keep own delta/C/D',
   feedback=True,grade='C',entry='net/net_vmamba_v4.py:SS2D'),
}


class ScanDependencyBlocked(RuntimeError):
    pass


def checked_file(key, rel):
    record=json.loads((SOURCES/'source_manifest.json').read_text())[key]
    digest=record['files_sha256'].get(rel)
    path=SOURCES/key/rel
    if digest is None or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ScanDependencyBlocked('Selective scan source integrity failed: '+key+'/'+rel)
    return path


def source_classes(key, rel, symbols, namespace=None):
    """Compile original, unmodified class/function AST bodies only."""
    path=checked_file(key,rel)
    nodes=[n for n in ast.parse(path.read_text()).body
           if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in symbols]
    if {n.name for n in nodes}!=set(symbols):
        raise ScanDependencyBlocked('Missing audited symbols: '+rel)
    env=dict(torch=torch,nn=nn,F=F,math=math,partial=functools.partial,
             Optional=Optional,Callable=Callable,Any=Any)
    env.update(namespace or {})
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return SimpleNamespace(**env)


def source_module(key, rel, name):
    path=checked_file(key,rel)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_preflight(method, cfg=None):
    canonical=ALIASES.get(method.lower())
    if canonical is None:
        return None
    from .dependencies import activate_project_dependencies
    dependency_identity=activate_project_dependencies()
    cfg=cfg or {}; spec=SPECS[canonical]
    identity=source_integrity(spec['source'])
    blockers=[]
    if identity['failures']: blockers.append('author source SHA256 mismatch: '+str(identity['failures']))
    for dependency in spec['deps']+[spec['kernel']]:
        try:
            if importlib.util.find_spec(dependency) is None:
                blockers.append('missing dependency: '+dependency)
            else:
                # Load extension to detect ABI mismatch, not only its file presence.
                importlib.import_module(dependency)
        except Exception as exc:
            blockers.append(f'{dependency} import/ABI failure: {type(exc).__name__}: {exc}')
    if cfg.get('scan_backend', 'author_cuda')!='author_cuda':
        blockers.append('Only author_cuda backend is permitted; no torch-loop/convolution substitute')
    feedback=cfg.get('feedback',spec['feedback'])
    if canonical=='mcf_mc_ss2d' and feedback:
        blockers.append('MCF source fusion has no encoder feedback')
    if canonical=='m3_crossscan' and cfg.get('forward_type','v2')!='v2':
        blockers.append('M3-CrossScan currently certifies source v2/core only')
    return dict(method=canonical,ready=not blockers,blockers=blockers,source_identity=identity,
        source_entry=spec['entry'],kernel=spec['kernel'],mechanism=spec['mechanism'],
        feedback=feedback,adaptation_grade=spec['grade'],scope='shared_backbone_mechanism_adaptation',
        torch_version=torch.__version__,cuda_version=torch.version.cuda,isolated_dependencies=dependency_identity,
        removes=['original encoder/decoder and original task heads']+
          (['HSI spectral/PCA branch; source FSS reshape layout retained'] if canonical=='msf_spatial' else
           ['CLIP, semantic third stream, original masked losses, source FFN; host LN/residual and pair-mean readout declared'] if canonical=='m3_crossscan' else
           ['VMamba encoder, CMSS extra pretraining']),
        native_or_full_paper_reproduction=False)


def load_mamba_interface():
    """Exact Mamba scan-only interface, avoiding unrelated LM/package imports."""
    from einops import rearrange,repeat
    import selective_scan_cuda
    root=Path(__file__).resolve().parents[1]/'.mechanism_deps/sources/mamba'
    identity=json.loads((root/'source_identity.json').read_text())
    rel='mamba_ssm/ops/selective_scan_interface.py'
    path=root/rel
    if hashlib.sha256(path.read_bytes()).hexdigest()!=identity['files'][rel]['sha256']:
        raise ScanDependencyBlocked('Official Mamba selective-scan interface SHA mismatch')
    symbols={'SelectiveScanFn','selective_scan_fn','selective_scan_ref'}
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in symbols]
    if {n.name for n in nodes}!=symbols: raise ScanDependencyBlocked('Mamba scan interface symbols missing')
    env=dict(torch=torch,F=F,rearrange=rearrange,repeat=repeat,selective_scan_cuda=selective_scan_cuda)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return SimpleNamespace(**env)

def load_scan_class(method):
    """Actual author constructor, with source-local dependencies isolated."""
    canonical=ALIASES.get(method.lower(),method)
    if canonical=='mcf_mc_ss2d':
        initializer=source_classes('mcfmamba','models/_vmamba/vmamba.py',['mamba_init']).mamba_init
        kernels=source_module('mcfmamba','models/_vmamba/csms6s.py','_mechanism_mcf_kernel')
        if not kernels.WITH_SELECTIVESCAN_MAMBA:
            raise ScanDependencyBlocked('MCF compiled mamba kernel not active; refusing author torch fallback')
        return source_classes('mcfmamba','models/utils/_mcfmamba/fuionmamba.py',['MC_SS2D'],
             dict(mamba_init=initializer,selective_scan_fn=kernels.selective_scan_fn)).MC_SS2D
    if canonical=='msf_spatial':
        from einops import repeat
        from timm.layers import DropPath
        interface=load_mamba_interface()
        return source_classes('msfmamba','modules/Mamba_v3.py',['Fuse_SS2D','FSSBlock'],
             dict(repeat=repeat,DropPath=DropPath,selective_scan_fn=interface.selective_scan_fn,
                  selective_scan_ref=interface.selective_scan_ref)).FSSBlock
    if canonical=='m3_crossscan':
        from einops import rearrange,repeat
        from timm.layers import DropPath,trunc_normal_
        kernels=source_module('m3amba','net/csms6s.py','_mechanism_m3_kernels')
        triton=source_module('m3amba','net/csm_triton.py','_mechanism_m3_triton')
        env={k:v for module in (kernels,triton) for k,v in vars(module).items() if not k.startswith('__')}
        env.update(rearrange=rearrange,repeat=repeat,DropPath=DropPath,trunc_normal_=trunc_normal_)
        return source_classes('m3amba','net/net_vmamba_v4.py',
             ['Linear2d','LayerNorm2d','Permute','SoftmaxSpatial','mamba_init',
              'SS2Dv0','SS2Dv2','SS2Dv3','SS2D'],env).SS2D
    raise KeyError(method)


class ScanSchedule(nn.Module):
    def __init__(self, method, widths, cfg):
        super().__init__()
        report=scan_preflight(method,cfg)
        if not report['ready']: raise ScanDependencyBlocked(json.dumps(report,ensure_ascii=False))
        self.method=report['method']; self.widths=tuple(widths)
        if len(widths)!=4 or any(c<=0 for c in widths): raise ValueError('Four positive host stage widths required')
        self.feedback=report['feedback']; self.metadata=report
        self.regularizers={}; self.scans=nn.ModuleList(); self.norms=nn.ModuleList()
        klass=load_scan_class(self.method)
        for c in widths:
            if self.method=='mcf_mc_ss2d':
                self.scans.append(klass(d_model=c,d_state=16,ssm_ratio=2.0,k_group=8))
            elif self.method=='msf_spatial':
                # Preserve source's non-permute reshape and reciprocal FSS formula.
                self.scans.append(klass(hidden_dim1=c,hidden_dim2=c,d_state=16,expand=.5,drop_path=0))
            else:
                self.norms.append(nn.LayerNorm(c))
                self.scans.append(klass(d_model=c,d_state=16,ssm_ratio=2.,forward_type='v2',channel_first=False))
        self.metadata.update(widths=list(widths),readout='source fused residual' if self.method=='mcf_mc_ss2d' else 'arithmetic mean of source-updated pair',
                             fp32_island=True,additional_trainable_projections=False)
    def reset(self): self.regularizers.clear()
    def before_stage(self,stage,a,b): return a,b
    def after_stage(self,stage,a,b):
        if a.ndim!=4 or a.shape!=b.shape or a.shape[1]!=self.widths[stage]:
            raise ValueError('Scan inputs require matching BCHW host stage features')
        if not a.is_cuda or not b.is_cuda:
            raise ScanDependencyBlocked('Author selective-scan benchmark requires CUDA tensors; no CPU fallback')
        with torch.autocast(device_type='cuda',enabled=False):
            if self.method=='mcf_mc_ss2d':
                z=self.scans[stage](a.float(),b.float()); return a,b,z.to(a.dtype)
            if self.method=='msf_spatial':
                aa,bb=self.scans[stage](a.float(),b.float())
            else:
                na=self.norms[stage](a.float().permute(0,2,3,1).contiguous())
                nb=self.norms[stage](b.float().permute(0,2,3,1).contiguous())
                da,db=self.scans[stage](na,nb)
                aa=a.float()+da.permute(0,3,1,2).contiguous()
                bb=b.float()+db.permute(0,3,1,2).contiguous()
            z=(aa+bb)*.5
        aa,bb,z=aa.to(a.dtype),bb.to(b.dtype),z.to(a.dtype)
        return (aa,bb,z) if self.feedback else (a,b,z)
    def readout(self,opt_features,sar_features,z_features): return z_features


def build_scan(method,widths,cfg=None):
    canonical=ALIASES.get(method.lower())
    return ScanSchedule(canonical,widths,cfg or {}) if canonical else None


preflight=scan_preflight