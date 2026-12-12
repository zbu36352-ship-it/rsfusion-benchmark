"""Strict, source-pinned specialized M-family entrypoints.

Native graphs are intentionally not coerced into the U-track ResNet/FPN graph.
`graph_only=True` permits random initialization for structural checks only.
It NEVER authorizes a benchmark result or substitutes a scan kernel.
"""
from __future__ import annotations
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / 'third_party_m' / 'specialized'
ALIASES = {'mcf_mamba': 'mcfmamba', 'm2_dino': 'm2dino'}
SPECS = {
 'mcfmamba': {'entrypoint': 'models.mcfmamba:MCFMamba', 'task': 'segmentation', 'dependencies': ['torch','timm','einops','fvcore','mamba_ssm'], 'weights': 'VMamba Tiny vssmtiny_dp01_ckpt_epoch_292.pth', 'output': 'dense class logits', 'required_loss': 'Fusion-0.1 config CE + Dice; CMSS separate masked-MSE pretraining'},
 'msfmamba': {'entrypoint': 'model.MSFMamba:Net', 'task': 'patch_classification', 'dependencies': ['torch','timm','einops','mamba_ssm','yaml'], 'weights': None, 'output': '(feature_map, patch class logits)', 'required_loss': 'cross entropy of patch class logits'},
 'm3amba': {'entrypoint': 'net.net_vmamba_v4:VSSM + train.py CLIP input path', 'task': 'masked_pixel_classification', 'dependencies': ['torch','timm','einops','fvcore','clip','triton','selective_scan_cuda_core'], 'weights': 'CLIP/ViT-B-32.pt', 'output': 'three dense logits at fixed 32x32 input', 'required_loss': 'three masked CE + cosine alignment, epoch weights and AutomaticWeightedLoss'},
 'm2dino': {'entrypoint': 'm2dino.models.m2dino:M2DINO', 'task': 'segmentation', 'dependencies': ['torch'], 'weights': 'SAT-493M distilled DINOv3 ViT-L/16', 'output': 'dense logits', 'required_loss': 'CE + 1.0 Dice + 0.5 fixed-Sobel boundary'},
 'mobanet': {'entrypoint': 'Net:Net', 'task': 'segmentation', 'dependencies': ['torch','cv2','timm','einops'], 'weights': 'DINOv2 ViT-L/14 (paper default) or explicitly separate SAM variant', 'output': 'training (main, optical_aux, auxiliary_aux) with MCRC; inference main only', 'required_loss': 'main CE + .01 (optical hard-pixel CE + auxiliary hard-pixel CE)'},
 'mfnet': {'entrypoint': 'UNetFormer_MMSAM:UNetFormer', 'task': 'segmentation', 'dependencies': ['torch','cv2','timm','einops'], 'weights': 'SAM ViT-L sam_vit_l_0b3195.pth', 'output': 'dense logits via original UNetFormer decoder', 'required_loss': 'upstream loss_calc CE'},
}

class StrictReproductionBlocked(RuntimeError):
    pass

def _key(method):
    key = ALIASES.get(method, method)
    if key not in SPECS:
        raise KeyError(f'Unknown specialized method: {method}')
    return key

def source_integrity(method):
    key = _key(method)
    manifest = json.loads((SOURCES / 'source_manifest.json').read_text())
    record = manifest[key]
    failures = []
    for rel, digest in record['files_sha256'].items():
        p = SOURCES / key / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            failures.append(rel)
    return {'repo': record['repo'], 'commit': record['commit'], 'checked_files': len(record['files_sha256']), 'failures': failures}

def preflight(method, config=None):
    """Read-only gate; ready means native graph construction prerequisites only.

    The root runner must also gate verified data, loss, preprocessing and weights.
    A successful structural check is deliberately separate from benchmark_ready.
    """
    cfg = dict(config or {})
    key = _key(method)
    spec = SPECS[key]
    integrity = source_integrity(key)
    blockers = []
    if integrity['failures']:
        blockers.append('upstream source checksum mismatch: ' + ', '.join(integrity['failures']))
    missing = [name for name in spec['dependencies'] if importlib.util.find_spec(name) is None]
    if missing:
        blockers.append('missing dependencies: ' + ', '.join(missing))
    if key == 'mcfmamba' and importlib.util.find_spec('selective_scan_cuda') is None:
        blockers.append('compiled selective_scan_cuda kernel absent; no surrogate SSM permitted')
    task = cfg.get('task', 'segmentation')
    if task != spec['task']:
        blockers.append(f'task mismatch: requested {task}; native task is {spec["task"]}; requires separate task contract')
    graph_only = cfg.get('graph_only', False)
    if not graph_only and cfg.get('native_kwargs',{}).get('pretrained') is False:
        blockers.append('native_kwargs.pretrained=false cannot satisfy pretrained native reproduction')
    weight_path = cfg.get('backbone_weights_path') or cfg.get('weights')
    alternate=cfg.get('native_kwargs',{}).get('backbone_weights_path')
    if alternate and weight_path and Path(alternate).resolve()!=Path(weight_path).resolve():
        blockers.append('native_kwargs checkpoint path differs from pinned checkpoint identity')
    if spec['weights'] and not graph_only:
        if not weight_path or not Path(weight_path).is_file():
            blockers.append('required pretrained checkpoint absent: ' + spec['weights'])
        elif not cfg.get('weights_sha256'):
            blockers.append('pretrained checkpoint identity SHA256 not pinned')
        elif hashlib.sha256(Path(weight_path).read_bytes()).hexdigest() != cfg['weights_sha256']:
            blockers.append('pretrained checkpoint SHA256 mismatch')
    if key == 'mfnet':
        native_path = SOURCES / key / 'weights' / 'sam_vit_l_0b3195.pth'
        if not native_path.is_file():
            blockers.append('upstream MFNet constructor requires weights/sam_vit_l_0b3195.pth relative to its source root; no random fallback')
    if key == 'm3amba':
        blockers.append('paper/source discrepancy unresolved: released train.py has no in-CLIP block adapters, sums CLIP vectors, no_grad cuts input-projection gradients; paper-faithful full graph is not established')
    if key == 'mobanet':
        blockers.append('paper/source CPIA mismatch: released DINOv2 forward adds CPIABlock prompts directly instead of paper Eq9 prompt-injected bottleneck Adapter; select a separately named released-code variant or resolve paper graph')
    return {'method': method, 'native_key': key, 'source': integrity, **spec, 'graph_only': bool(graph_only), 'ready': not blockers, 'benchmark_ready': False, 'blockers': blockers, 'claim': 'source-pinned native graph; not paper numerical reproduction'}

@contextlib.contextmanager
def _native_context(path, prefixes):
    """Temporary import namespace/CWD/argv isolation for legacy absolute imports."""
    saved_modules = {n: m for n,m in list(sys.modules.items()) if any(n == p or n.startswith(p+'.') for p in prefixes)}
    for n in saved_modules:
        del sys.modules[n]
    old_path, old_argv, old_cwd = list(sys.path), list(sys.argv), os.getcwd()
    sys.path.insert(0, str(path)); sys.argv = [str(path / 'native_build.py')]
    os.chdir(path)
    try:
        yield
    finally:
        for n in list(sys.modules):
            if any(n == p or n.startswith(p+'.') for p in prefixes):
                del sys.modules[n]
        sys.modules.update(saved_modules)
        sys.path[:], sys.argv[:] = old_path, old_argv
        os.chdir(old_cwd)

def build(method, config=None):
    """Construct untouched upstream graph after preflight, never approximations."""
    cfg = dict(config or {})
    report = preflight(method, cfg)
    if not report['ready']:
        raise StrictReproductionBlocked(json.dumps(report, ensure_ascii=False))
    key = report['native_key']; path = SOURCES / key
    kwargs = dict(cfg.get('native_kwargs', {}))
    if key == 'm2dino':
        with _native_context(path / 'src', ['m2dino']):
            klass = importlib.import_module('m2dino.models.m2dino').M2DINO
            kwargs.setdefault('backbone_weights_path', cfg.get('backbone_weights_path', cfg.get('weights', '__structural_random_only__')))
            kwargs.setdefault('num_classes', cfg.get('num_classes', 7))
            if kwargs.get('variant','full') != 'full' or kwargs.get('peft_mode','m2dino') != 'm2dino':
                raise StrictReproductionBlocked('Full M2-DINO entrypoint requires variant=full and peft_mode=m2dino; ablations must have distinct identities')
            model = klass(**kwargs)
            if cfg.get('graph_only',False):
                # Upstream constructor expects a checkpoint and leaves tokens empty.
                # For random structural tests invoke its own initialization method.
                model.backbone.init_weights()
            if not cfg.get('graph_only',False):
                _check_loaded_weights(model.backbone, kwargs['backbone_weights_path'])
            criterion = importlib.import_module('m2dino.losses').M2DINOSegmentationLoss()
            return _m2_interface(model, criterion)
    if key == 'mcfmamba':
        with _native_context(path, ['models']):
            klass = importlib.import_module('models.mcfmamba').MCFMamba
            if not cfg.get('graph_only',False):
                dual = importlib.import_module('models.utils._mcfmamba.dual_vmamba')
                dual.VSSM_kwargs['VssmTiny']['weights'] = str(Path(cfg['weights']).resolve())
            kwargs.setdefault('pretrained', not cfg.get('graph_only',False))
            kwargs.setdefault('num_classes', cfg.get('num_classes',7))
            return klass(**kwargs)
    if key == 'msfmamba':
        with _native_context(path, ['model','modules']):
            return importlib.import_module('model.MSFMamba').Net(**kwargs)
    if key == 'mfnet':
        with _native_context(path, ['MedSAM']):
            return importlib.import_module('UNetFormer_MMSAM').UNetFormer(**kwargs)
    if key == 'mobanet':
        with _native_context(path, ['Model','Net']):
            args = importlib.import_module('Model.cfg').parse_args()
            for name,value in cfg.get('runtime_args',{}).items():
                setattr(args,name,value)
            args.dinov2_ckpt = cfg.get('weights',args.dinov2_ckpt)
            args.dinov2_hub_dir = str(path/'dinov2_hub')
            args.dinov2_strict = True
            return _moba_interface(importlib.import_module('Net').Net(runtime_args=args, **kwargs))
    raise StrictReproductionBlocked('No certified full-graph constructor for '+key)

def _check_loaded_weights(backbone, checkpoint_path):
    """Catch upstream's warn-and-continue checkpoint load behavior."""
    import torch
    state = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    for wrapper in ['model','teacher']:
        if wrapper in state:
            state = state[wrapper]
    loaded = 0
    for name,param in backbone.state_dict().items():
        if not any(part in name for part in ['hm3e_adapters.', 'aux_projector.', 'peft_adapters.']):
            if name not in state or state[name].shape != param.shape:
                raise StrictReproductionBlocked('checkpoint missing/mismatched frozen backbone tensor: '+name)
            if not torch.equal(param.detach().cpu(),state[name].cpu().to(param.dtype)):
                raise StrictReproductionBlocked('checkpoint failed exact load: '+name)
            loaded += param.numel()
    if not loaded:
        raise StrictReproductionBlocked('No frozen pretrained backbone weights were verified')

def load_exact_component(method, component):
    """Operator verification only; never a replacement full-method build."""
    key = _key(method)
    check = source_integrity(key)
    if check['failures']:
        raise StrictReproductionBlocked('component source integrity failure')
    if key == 'm2dino':
        with _native_context(SOURCES/key/'src',['m2dino']):
            modules = {'HM3EAdapter':'m2dino.models.adapters.hm3e','GatedLateralModule':'m2dino.models.fusion.glm','M2DINOSegmentationLoss':'m2dino.losses'}
            return getattr(importlib.import_module(modules[component]),component)
    if key == 'mobanet' and component == 'CrossEntropy2d_ignore':
        # utils.py has dataset/CUDA side effects; compile the original class AST only.
        import ast
        import torch
        tree=ast.parse((SOURCES/key/'utils.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==component)
        namespace={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCES/key/'utils.py'),'exec'),namespace)
        return namespace[component]
    paths = {'mobanet':'Model/models/ImageEncoder/vit/peft_modules.py','mfnet':'MedSAM/models/common/loralib/layers.py'}
    if key not in paths:
        raise KeyError('No standalone verified component loader for '+key)
    spec=importlib.util.spec_from_file_location('_m_exact_'+key,SOURCES/key/paths[key]); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,component)


def _m2_interface(native, criterion):
    import torch
    class NativeM2Interface(torch.nn.Module):
        """Transparent 2-input/mandatory-loss bridge; no feature graph edits."""
        def __init__(self):
            super().__init__()
            self.native = native
            self.native_criterion = criterion
        @property
        def backbone(self):
            return self.native.backbone
        def forward(self, optical, auxiliary):
            return self.native(optical, auxiliary)
        def loss(self, optical, auxiliary, target):
            return self.native_criterion(self.native(optical, auxiliary), target)
    return NativeM2Interface()


def _moba_interface(native):
    import torch
    class NativeMoBaInterface(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.native = native
        def forward(self, optical, auxiliary):
            # Upstream eval() does not override its default mode='Train'.
            return self.native(optical, auxiliary, mode='Train' if self.training else 'Test')
    return NativeMoBaInterface()
