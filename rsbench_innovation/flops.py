"""FP32 fusion-only accounting; host/head execution supplies real features but is not counted.

Hooks and temporary external-function wrappers are restored even on exceptions.
This measurement context is single-threaded; do not share its model concurrently.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from .flops_ops import Counter, spec


@contextmanager
def module_scopes(model, counter):
    handles = []
    owners = {}
    for group, root in [('fusion',getattr(model,'fusion',None)), ('encoders',getattr(model,'encoders',None)), ('head',getattr(model,'head',None))]:
        if root is not None:
            for name, module in root.named_modules():
                owners[id(module)] = (group, group+('.'+name if name else ''))
    def pre(module, args):
        counter.stack.append(owners[id(module)])
    def post(module, args, out):
        counter.stack.pop()
    try:
        for module in model.modules():
            if id(module) in owners:
                handles.append(module.register_forward_pre_hook(pre))
                handles.append(module.register_forward_hook(post, always_call=True))
        yield
    finally:
        for handle in handles: handle.remove()
        counter.stack.clear()


def scan_flops(u, A, skip=False, bias=False, softplus=False, gate=False):
    b,d,l = u.shape
    state = A.shape[-1]
    return 8*b*d*l*state + (int(bias)+2*int(softplus)+2*int(skip)+6*int(gate))*b*d*l


def idwt_haar_flops(coefficients):
    """Separable synthesis; explicit zero coefficient arrays remain active filters."""
    ll, (lh,hl,hh) = coefficients
    coeffs = [ll,lh,hl,hh]
    first = next((x for x in coeffs if x is not None), None)
    if first is None: raise ValueError('Empty IDWT coefficients')
    active = [x is not None for x in coeffs]
    # PyWavelets combines the last axis first, then the first spatial axis.
    # dwt2 returns cH='da', cV='ad': last-axis pairs are aa/ad and da/dd.
    intermediates = int(active[0] or active[2])+int(active[1] or active[3])
    return 4*first.size*sum(active)+8*first.size*intermediates


@contextmanager
def external_rules(model, counter):
    from .model import swin_methods
    audits = []
    with ExitStack() as stack:
        method = getattr(model,'method','')
        method = swin_methods().get(method, method)
        if method in {'refnet_r18_fpn64','mambadiffusion_r18_fpn64'}:
            from .extended import ref_source
            if method=='refnet_r18_fpn64':source=ref_source()
            else:
                from .mambadiffusion import mambadiffusion_source
                source=mambadiffusion_source()
            backend = source.selective_scan_cuda_core
            original = backend.fwd
            def scan(*args, **kwargs):
                if kwargs or len(args)!=9:
                    raise ValueError('Selective-scan backend ABI changed; re-audit formula')
                u,delta,A,B,C,D,bias,softplus,nrows = args
                if u.is_complex() or A.is_complex(): raise ValueError('Complex scan is not covered')
                f = scan_flops(u,A,D is not None,bias is not None,bool(softplus))
                counter.record('external::selective_scan_cuda_core.fwd', [spec(t) for t in args if isinstance(t,torch.Tensor)], [spec(u)], f,
                    'serial reference 8BDLN+(bias+2softplus+2skip)BDL; directions already included in D', 'THEORETICAL_ESTIMATE')
                counter.suppressed += 1
                try: return original(*args)
                finally: counter.suppressed -= 1
            stack.enter_context(patch.object(backend,'fwd',scan))
            audits.append({'component':method+' selective scan CUDA core','coverage':'explicit serial recurrence estimate; ATen projection/norm/CrossMerge counted separately','expected_call_count':16 if method=='refnet_r18_fpn64' else 72})
        if method == 'whfnet_r18_fpn64':
            wave = model.fusion.wave
            env = wave.__globals__
            pywt = env['pywt']
            old_dwt,old_idwt,old_normalize = pywt.dwt2,pywt.idwt2,env['channel_normalize']
            def assert_haar(args, kwargs):
                w = args[1] if len(args)>1 else kwargs.get('wavelet')
                mode = args[2] if len(args)>2 else kwargs.get('mode','symmetric')
                if w not in ('haar','db1') or mode != 'symmetric':
                    raise ValueError('Only audited Haar/symmetric wavelet covered')
            def dwt(*args, **kwargs):
                assert_haar(args,kwargs)
                image = args[0]
                if any(v%2 for v in image.shape[-2:]): raise ValueError('DWT formula requires even spatial shape')
                out = old_dwt(*args,**kwargs)
                counter.record('external::pywt.dwt2', [{'shape':list(image.shape),'dtype':str(image.dtype)}], [], 8*image.size,
                    'Haar separable FIR FMA2:8*C*H*W', 'THEORETICAL_ESTIMATE')
                return out
            def idwt(*args, **kwargs):
                assert_haar(args,kwargs)
                out = old_idwt(*args,**kwargs)
                counter.record('external::pywt.idwt2', [{'active_coefficients':[x is not None for x in (args[0][0],*args[0][1])]}],
                    [{'shape':list(out.shape),'dtype':str(out.dtype)}], idwt_haar_flops(args[0]),
                    '2*K*M per active synthesis filter/stage; None omitted, explicit zeros retained; Haar K=2', 'THEORETICAL_ESTIMATE')
                return out
            def normalize(image):
                f = sum(3*channel.size+1 for channel in image if np.max(channel)>np.min(channel))
                counter.record('external::numpy.channel_normalize', [{'shape':list(image.shape),'dtype':str(image.dtype)}], [], f,
                    'nonconstant channel:(x-min)/(max-min)*255=3q+1; comparisons/casts excluded', 'REFERENCE_EXPANSION')
                return old_normalize(image)
            def wrapped_wave(input_tensor, log_transform=False, wavelet='haar'):
                if log_transform:
                    counter.record('external::numpy.SAR_abs_eps_log1p', [spec(input_tensor)], [], 3*input_tensor.numel(),
                        'abs+epsilon+log1p=3E', 'REFERENCE_EXPANSION')
                return wave(input_tensor,log_transform=log_transform,wavelet=wavelet)
            stack.enter_context(patch.object(pywt,'dwt2',dwt))
            stack.enter_context(patch.object(pywt,'idwt2',idwt))
            stack.enter_context(patch.dict(env, {'channel_normalize':normalize}))
            stack.enter_context(patch.object(model.fusion,'wave',wrapped_wave))
            audits.append({'component':'WHFNet CPU NumPy/PyWavelets','coverage':'SAR transform + DWT + BOTH LL/high reconstructions + BOTH channel normalizations; CPU transfers excluded','expected_dwt_calls':2,'expected_idwt_calls':4,'expected_normalize_calls':4})
        if method == 'sigma_r18_fpn64':
            backend=model.fusion.backend;original=backend.scan
            def sigma_scan(*args,**kwargs):
                if kwargs or len(args)!=9:raise ValueError('Sigma scan ABI changed')
                u,delta,A,B,C,D,bias,softplus,nrows=args
                counter.record('external::sigma.selective_scan', [spec(x) for x in args if isinstance(x,torch.Tensor)], [spec(u)],
                    scan_flops(u,A,D is not None,bias is not None,bool(softplus)),
                    'native recurrence reference 8BDLN+(bias+2softplus+2skip)BDL; group/direction dimensions included; CPU diagnostic backend arithmetic suppressed', 'THEORETICAL_ESTIMATE')
                counter.suppressed+=1
                try:return original(*args)
                finally:counter.suppressed-=1
            stack.enter_context(patch.object(backend,'scan',sigma_scan))
            audits.append({'component':'Sigma selective scan','expected_call_count':24,'coverage':'CroMB2*4 + ConMB1*4 + CVSS1*12; CPU reference / CUDA core same recurrence'})
        if method in {'fmtunet_r18_fpn64','mcfmamba_r18_fpn64'}:
            backend=model.fusion.backend;original=backend.scan
            def mamba2_scan(u,delta,A,B,C,D,delta_bias,delta_softplus=True,**kwargs):
                if kwargs:raise ValueError('Unexpected Mamba bridge arguments')
                counter.record('external::mamba2.selective_scan',[spec(t) for t in (u,delta,A,B,C,D,delta_bias)],[spec(u)],
                    scan_flops(u,A,True,True,bool(delta_softplus)),
                    'grouped serial reference 8BDLN+(bias+2softplus+2skip)BDL; direction/group already included in D; gate/conv/projection outside boundary', 'THEORETICAL_ESTIMATE')
                counter.suppressed+=1
                try:return original(u,delta,A,B,C,D,delta_bias,delta_softplus)
                finally:counter.suppressed-=1
            stack.enter_context(patch.object(backend,'scan',mamba2_scan))
            audits.append({'component':method,'expected_call_count':16 if method=='fmtunet_r18_fpn64' else 10,'coverage':'FMT4SMFx4Mamba; MCF4eight-group fusion+6four-group decoder scans; CPU reference / CUDA core recurrence'})
        yield audits


def count_model(model, optical, sar):
    """Count one registered 256 square FP32 eval forward; no labels/backward."""
    from .model import swin_methods
    model_method = getattr(model, 'method', '')
    method = swin_methods().get(model_method, model_method)
    if optical.shape != (1,3,256,256) or sar.shape != (1,1,256,256):
        raise ValueError('Protocol inputs must be RGB[1,3,256,256], SAR[1,1,256,256]')
    if optical.dtype != torch.float32 or sar.dtype != torch.float32:
        raise ValueError('GFLOPs reference inputs must be FP32')
    if any(p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError('GFLOPs reference parameters must be FP32')
    training = {m:m.training for m in model.modules()}
    matmul,cudnn = torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    counter = Counter(exclude_auxiliary_mse=getattr(model,'method','')=='pad_r18_fpn64',count_groups={'fusion'})
    try:
        model.eval()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        # Dispatch observation can select a different fused convolution backend.
        # Use the same unfused backend for both reference and counted forwards;
        # this affects reference measurement only, never training/inference policy.
        with torch.backends.cudnn.flags(enabled=False), torch.backends.mkldnn.flags(enabled=False), torch.inference_mode(), torch.autocast(optical.device.type,enabled=False):
            # Verify observation adds no numerical changes to the actual prediction.
            reference = model(optical,sar)
            with module_scopes(model,counter), external_rules(model,counter) as audits, counter:
                output = model(optical,sar)
            torch.testing.assert_close(output,reference,rtol=1e-5,atol=1e-6)
            if not bool(torch.isfinite(output).all()): raise FloatingPointError('Nonfinite GFLOPs reference output')
        report = counter.result(batch=1)
        if getattr(model,'method','')=='mrfs_r18_fpn64':
            auxiliary_counter=Counter(count_groups={'fusion'})
            with torch.inference_mode(),torch.autocast(optical.device.type,enabled=False),auxiliary_counter:
                auxiliary=model.fusion.image_loss(torch.zeros((1,256,256),device=optical.device,dtype=torch.long))
            extra=auxiliary_counter.result(batch=1)
            if extra['unsupported_count']:raise RuntimeError('Uncounted MRFS training image-loss operators: '+str(extra['unsupported']))
            report['GFLOPs_training_image_loss_forward']=extra['GFLOPs_fusion']
            report['training_image_loss_operator_ledger']=extra['operator_ledger']
            report['image_fusion_head_included_in_inference_cost']=True
        if method in {'taffn_r18_fpn64','cfformer_r18_fpn64'}:
            report['training_attention_recomputation']='exact query chunks checkpointed; backward additionally recomputes attention forward; not included in inference GFLOPs'
            # Checkpointed chunks contain matmul, softmax and CFFormer scaling only.
            report['GFLOPs_training_attention_recomputation_estimate']=sum(row['FLOPs'] for row in report['operator_ledger'] if row['group']=='fusion' and ('pam' in row['module'] or 'cross_attn' in row['module']) and any(op in row['operator'] for op in (('bmm','softmax') if model.method=='taffn_r18_fpn64' else ('bmm','softmax','mul.'))))/1e9

        if getattr(model,'method','')=='fdmfnet_r18_fpn64':
            # CLUB includes BxB pairs; measure auxiliary forward at the actual train B16.
            mi_counter=Counter(count_groups={'fusion'})
            with torch.random.fork_rng(devices=[]),torch.inference_mode(),torch.autocast(optical.device.type,enabled=False):
                bands=[torch.zeros(16,512,8,8,device=optical.device) for _ in range(4)]
                with mi_counter:
                    mi=sum(c(h,l)+c.learning_loss(h,l) for c,h,l in zip(model.fusion.club,bands[:2],bands[2:]))
                    mi=.01*mi-.05*model.fusion.mine(bands[2],bands[3]).squeeze()
            extra=mi_counter.result(batch=16)
            if extra['unsupported_count']:raise RuntimeError('Uncounted FDMF MI loss '+str(extra['unsupported']))
            report['GFLOPs_training_MI_forward_per_pair_B16']=extra['GFLOPs_fusion']
            report['training_MI_operator_ledger_B16']=extra['operator_ledger']
            report['training_recomputation']='exact global-attention query chunks256 checkpointed; attention algebra recomputed in backward, no spatial reduction'
            report['GFLOPs_attention_recomputation_forward_estimate']=sum(row['FLOPs'] for row in report['operator_ledger'] if '.attn' in row['module'] and any(op in row['operator'] for op in ('bmm','softmax','mul.')))/1e9
        if getattr(model,'method','') in {'msffnet_r18_fpn64','affnet_r18_fpn64'}:
            report['wavelet_cost']='pytorch_wavelets 1.3.0 convolution/transposed-convolution operations observed by ATen; FMA2, declared FIR work including boundary taps'
        external_counts = {}
        for row in report['operator_ledger']:
            if row['operator'].startswith('external::'):
                external_counts[row['operator']] = external_counts.get(row['operator'],0)+row['calls']
        if getattr(model,'method','')=='refnet_r18_fpn64' and external_counts.get('external::selective_scan_cuda_core.fwd')!=16:
            raise ValueError('REF-Net opaque scan coverage differs from audited 16 calls')
        if method=='mambadiffusion_r18_fpn64' and external_counts.get('external::selective_scan_cuda_core.fwd')!=72:
            raise ValueError('MambaDiffusion opaque scan coverage differs from audited 72 calls')
        if getattr(model,'method','')=='whfnet_r18_fpn64':
            expected = {'external::pywt.dwt2':2,'external::pywt.idwt2':4,'external::numpy.channel_normalize':4,'external::numpy.SAR_abs_eps_log1p':1}
            if external_counts != expected: raise ValueError('WHFNet outside-ATen coverage mismatch')
        if method=='sigma_r18_fpn64' and external_counts.get('external::sigma.selective_scan')!=24:
            raise ValueError('Sigma requires all24 scan calls including12 decoder blocks')
        if method=='sigma_r18_fpn64':
            report['training_recomputation']='CroMB, ConMB and twelve CVSS blocks checkpointed; source stochastic depth RNG preserved; inference FLOPs exclude backward recomputation'
            report['GFLOPs_checkpoint_recomputation_forward_estimate']=report['GFLOPs_fusion']
        if getattr(model,'method','') in {'fmtunet_r18_fpn64','mcfmamba_r18_fpn64'}:
            expected=16 if model.method=='fmtunet_r18_fpn64' else 10
            if external_counts.get('external::mamba2.selective_scan')!=expected:raise ValueError('Mamba2 scan coverage mismatch')
            report['training_recomputation']='mechanism blocks checkpointed, including all Mamba fusion/decoder or GMM blocks; inference GFLOPs exclude backward recomputation'
            report['training_recomputation_forward_upper_bound_GFLOPs']=report['GFLOPs_fusion']
            report['CMSS_pretraining_included']=False
        report.update({
            'outside_trace_audits': audits, 'external_call_counts': external_counts,
            'mode': 'eval + inference_mode; FP32; autocast=False; TF32=False',
            'input_shapes': [list(optical.shape),list(sar.shape)], 'output_shape':list(output.shape),
            'output_matches_uninstrumented_forward':True,
            'scope_definition': {'fusion':'fusion/adapter operations, frequency encoders and external kernels; registered backbone and FPN64 arithmetic are excluded'},
            'counter_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'limitations':['declared reference mathematical work, not GPU instruction counts or latency',
                'FFT, scan and wavelet are declared estimates; no compiler dead-code optimization assumed',
                'outside-trace audit applies to the current source-pinned innovation implementations'],
        })
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32=matmul
        torch.backends.cudnn.allow_tf32=cudnn
        # Restore original train() bookkeeping, notably REF checkpoint switches.
        model.train(training[model])
        for module,mode in training.items(): module.training=mode


def measure(cfg, device, model=None):
    from . import runtime
    from .model import build
    runtime.validate(cfg)
    if int(cfg['mechanism']['image_size'])!=256:
        raise ValueError('UNIFIED_INFERENCE_FMA2_V1_20261021 requires registered image_size=256')
    supplied_model = model is not None
    if model is None: model=build(cfg).to(device)
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(100)
        optical=torch.randn(1,3,256,256,device=device,dtype=torch.float32)
        sar=torch.randn(1,1,256,256,device=device,dtype=torch.float32)
        result=count_model(model,optical,sar)
    result.update({'method':cfg['method'],'config_sha256':runtime.digest(cfg),
        'source_sha256':runtime.source_lock()['sha256'],'reference_inputs':'synthetic standard normal; torch seed100; no labels',
        'reference_input_sha256':[hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in (optical,sar)],
        'weights':'caller-supplied model' if supplied_model else 'architecture initialization',
        'device':str(device),'torch':torch.__version__,'cuda':torch.version.cuda,
        'scope':'STRUCTURAL_COMPUTE_NOT_ACCURACY','ranking_eligible':False})
    return result


def require_complete(report):
    if report['unsupported_count']:
        names=sorted({r['operator'] for r in report['unsupported']})
        raise ValueError('GFLOPs incomplete; unsupported operators: '+', '.join(names))
    return report
