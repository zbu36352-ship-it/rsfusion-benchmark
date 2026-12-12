"""M track: share evaluation contracts, retain method-specific native graphs.

This package never falls back to the U-track ResNet/FPN model. A source graph
check is distinct from a trained benchmark and from reproducing paper scores.
"""
import importlib
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Method:
    id:str
    name:str
    workbook_id:int
    backend:str
    task:str
    group:str
    required:tuple[str,...]
    loss_kind:str
    ignore_index:int=255


METHODS={m.id:m for m in [
 Method('cmx','CMX',4,'interaction','segmentation','stage_feedback',('stage-specific MiT channels/heads','norm->FRM->FFM','rectified pair to next patch embed','official decoder'), 'ce'),
 Method('asanet','ASANet',5,'interaction','segmentation','stage_feedback',('dual ConvNeXtV2','SFM residual updates','CFM channel-softmax','decoder and auxiliary supervision'), 'native'),
 Method('pad','PAD',6,'interaction','segmentation','fourier_pyramid',('SCF->FFT->PSC/ASF->IFFT','no encoder feedback','all-scale penalty with author weights','decoder auxiliary supervision'), 'native'),
 Method('cmfnet','CMFNet',7,'pyramid','segmentation','joint_pyramid',('four-scale common token grid','cross->self attention','author value-path convention','reconstruction','fifth-scale SE','SegNet unpool indices'), 'nll'),
 Method('ftransunet','FTransUNet',8,'pyramid','segmentation','asymmetric_token',('SFF feedback to optical branch only','independent patch embeddings with author shared position parameter','3SA+6MBA+3SA','four unconstrained learned mixing scalars','skip decoder'), 'ce'),
 Method('mft','MFT',9,'pyramid','patch_classification','spectral_query',('HSI Conv3D/HetConv','auxiliary CLS query','HSI+CLS keys/values','author head projection','fixed notebook variant and patch preprocessing'), 'ce'),
 Method('phfnet','PHFNet',10,'pyramid','sparse_pixel_classification','recurrent_pyramid',('four-level dual paths','full AMF style statistics','coarse-to-fine iConvGRU','sparse CE mask'), 'ce',-1),
 Method('mcf_mamba','MCF-Mamba',11,'specialized','segmentation','selective_scan',('dual VMamba','eight-route MC_SS2D','each modality own scan parameters','shared aggregate readout','author decoder','no fabricated feedback'), 'native'),
 Method('msfmamba','MSFMamba',12,'specialized','patch_classification','spectral_scan',('HSI Conv3D and auxiliary Conv2D','spectral/spatial scans','FSS updated pairs consumed downstream','classification head'), 'native'),
 Method('m2_dino','M²-DINO',13,'specialized','segmentation','foundation_adaptation',('locked DINO generation and checkpoint','H-M3E dense expert routing','GLM','TASC','original freeze and training objective'), 'native'),
 Method('mobanet','MoBaNet',14,'specialized','segmentation','foundation_adaptation',('CPIA prompts inside frozen ViT','DGFM','MCRM masking','hard-pixel auxiliary CE','training-only heads excluded from actual inference'), 'native'),
 Method('m3amba','M³amba',18,'specialized','masked_pixel_classification','semantic_scan',('CLIP semantics and preprocessing','three cross-scan branches','three dense prediction heads','masked pixel objectives'), 'native'),
 Method('mfnet','MFNet',19,'specialized','segmentation','foundation_adaptation',('SAM checkpoint','in-block MMAdapter/MMLoRA','DFM and multiscale reconstruction','UNetFormer decoder','LoRA/adapter freeze rules'), 'native'),
 Method('sa_gate','SA-Gate',24,'interaction','segmentation','stage_feedback',('FSP and modality-axis softmax','merge uses original inputs','author updated pair propagation','first/last merge decoder wiring','auxiliary loss'), 'native'),
]}


class ReproductionBlocked(RuntimeError):pass


def artifact(record,label,issues):
    if not isinstance(record,dict) or not record.get('path') or not record.get('sha256'):
        issues.append(label+' requires an artifact path and SHA256');return None
    path=Path(record['path']);path=path if path.is_absolute() else ROOT/path
    if not path.is_file():issues.append(label+' artifact absent: '+str(path));return None
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
        issues.append(label+' artifact SHA256 mismatch');return None
    return path


def method(method_id):
    if method_id not in METHODS:raise ValueError('Unregistered M method: '+str(method_id))
    return METHODS[method_id]


def preflight(config):
    spec=method(config['method'])
    purpose=config.get('purpose','graph_check')
    if purpose not in ['graph_check','benchmark']:raise ValueError('purpose must be graph_check or benchmark')
    issues=[]
    detail={}
    if config.get('task',spec.task)!=spec.task:issues.append('Task differs from native method contract: '+spec.task)
    if purpose=='benchmark':
        if config.get('model',{}).get('graph_only') or config.get('model',{}).get('initialization')=='scratch_audit':
            issues.append('Diagnostic graph_only/scratch_audit mode is forbidden in a benchmark')
        for field in ['dataset','checkpoint','preprocessing','loss','source_identity']:
            if not config.get(field):issues.append('Required benchmark record absent: '+field)
        for field in ['dataset','checkpoint','preprocessing','source_identity','training_receipt']:
            artifact(config.get(field),field,issues)
        if config.get('implementation_identity') not in ['author_code_native_graph','declared_mechanism_transfer']:
            issues.append('Explicit implementation identity required; architecture transfer must not be called native reproduction')
        if config.get('implementation_identity')=='author_code_native_graph' and config.get('model',{}).get('variant')=='controlled_r18':
            issues.append('Controlled R18 adaptation cannot carry native implementation identity')
        receipt_path=artifact(config.get('training_receipt'),'training_receipt',[])
        if receipt_path:
            receipt=json.loads(receipt_path.read_text())
            if receipt.get('status')!='COMPLETED' or receipt.get('method')!=spec.id:
                issues.append('Training receipt does not identify a completed run for this method')
            for field in ['checkpoint','dataset','source_identity','preprocessing']:
                if receipt.get(field+'_sha256')!=config.get(field,{}).get('sha256'):
                    issues.append('Training receipt does not match '+field)
            digest=hashlib.sha256(json.dumps(config.get('model',{}),sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if receipt.get('model_config_sha256')!=digest:issues.append('Training receipt model architecture/freeze configuration mismatch')
    backend=importlib.import_module('rsbench_m.'+spec.backend)
    if hasattr(backend,'preflight'):
        try:
            detail=backend.preflight(spec.id,config.get('model',{}))
            if isinstance(detail,dict):
                for issue in detail.get('blockers',[]):issues.append(str(issue))
        except Exception as exc:issues.append(type(exc).__name__+': '+str(exc))
    return {'method':spec.id,'task':spec.task,'purpose':purpose,'status':'BLOCKED' if issues else 'PREFLIGHT_ONLY',
            'blockers':issues,'required_mechanisms':list(spec.required),
            'native_preflight':detail,
            'scope':'Preflight is not model execution, source equivalence or paper-score reproduction'}


def build(config):
    spec=method(config['method']);report=preflight(config)
    if report['blockers']:raise ReproductionBlocked('; '.join(report['blockers']))
    backend=importlib.import_module('rsbench_m.'+spec.backend)
    return backend.build(spec.id,config.get('model',{}))
