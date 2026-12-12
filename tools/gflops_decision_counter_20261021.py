"""Audited expanded mathematical forward work; never hardware-instruction FLOPs."""
import argparse
import collections
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
import yaml

ROOT=Path('/root/projects/rsfusion-benchmark')
sys.path.insert(0,str(ROOT))


def tensors(value):
    return [x for x in tree_flatten(value)[0] if isinstance(x,torch.Tensor)]


def size(x):return x.numel() if isinstance(x,torch.Tensor) else 0
def shape(x):return list(x.shape) if isinstance(x,torch.Tensor) else str(x)
def floating(x):return isinstance(x,torch.Tensor) and (x.is_floating_point() or x.is_complex())


class ExpandedCounter(TorchDispatchMode):
    VERSION='EXTENDED_ATEN_MATH_DECISION_V1_20261021'
    MEMORY={'view','_unsafe_view','reshape','reshape_as','flatten','squeeze','squeeze_','unsqueeze','unsqueeze_',
            'permute','transpose','t','contiguous','clone','detach','detach_','alias','slice','select','split','split_with_sizes',
            'unbind','chunk','expand','expand_as','repeat','cat','stack','roll','flip','unfold','as_strided','as_strided_',
            'empty','empty_like','empty_strided','new_empty','new_empty_strided','new_zeros','new_full','zeros','zeros_like',
            'ones','ones_like','full','full_like','copy_','_to_copy','to','lift_fresh','lift_fresh_copy','fill_','zero_',
            'constant_pad_nd','reflection_pad2d','replication_pad2d','index','index_put_','index_select','gather','scatter_',
            'scatter','masked_fill','masked_fill_','where','is_contiguous','resolve_conj','_conj','conj','conj_physical',
            'real','imag','view_as_real','view_as_complex','complex','meshgrid','arange','linspace','scalar_tensor',
            'dropout','native_dropout','_local_scalar_dense','item','isfinite','isnan','isinf','any','all',
            'bitwise_and','bitwise_or','bitwise_not','logical_and','logical_or','logical_not','remainder',
            'pad','broadcast_tensors','fft_fftshift','fft_ifftshift'}
    ONE={'add','add_','sub','sub_','rsub','mul','mul_','div','div_','true_divide','floor_divide','neg','negative','reciprocal',
         'sqrt','rsqrt','exp','exp_','expm1','log','log2','log10','log1p','sin','cos','tan','atan','atan2','acos','asin',
         'tanh','pow','square','round','floor','ceil','trunc','sign','sgn','digamma','lgamma'}
    COMPARISON={'gt','ge','lt','le','eq','ne','maximum','minimum','clamp','clamp_','clamp_min','clamp_max',
                'relu','relu_','hardtanh','hardtanh_','threshold'}

    def __init__(self):
        super().__init__();self.ops={};self.unknown={};self.total=0.;self.comparisons=0;self.fft=0.;self.integer_ops=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        out=func(*args,**kwargs)
        name=func._schema.name
        op=name.split('::')[-1]
        out_t=tensors(out);y=out_t[0] if out_t else None
        n=size(y);ins=tensors(args);x=ins[0] if ins else None
        count,compare,kind,note=0.,0,'exact_formula',''
        hasfloat=floating(y) or floating(x)
        if not hasfloat:
            kind='integer_or_boolean_not_FLOPs'
        elif op in self.MEMORY:
            kind='memory_index_control_not_FLOPs'
        elif op in self.COMPARISON:
            compare=n*(2 if op in {'clamp','clamp_','hardtanh','hardtanh_'} else 1)
            kind='comparison_selection_not_FLOPs'
        elif op in self.ONE:
            count=n
            if (y is not None and y.is_complex()) or (x is not None and x.is_complex()):
                if op in {'add','add_','sub','sub_'}:count=2*n
                elif op in {'mul','mul_'}:
                    complex_inputs=sum(t.is_complex() for t in ins)
                    scalar_complex=any(isinstance(a,complex) for a in args)
                    count=(6 if complex_inputs>=2 or (complex_inputs and scalar_complex) else 2)*n
                elif op in {'div','div_','true_divide'}:count=(11 if len(ins)>1 and ins[1].is_complex() else 2)*n
                elif op=='neg':count=2*n
                elif op=='exp':count=5*n
                else:kind='unknown';count=0
            if op in {'add','add_','sub','sub_'} and kwargs.get('alpha',1)!=1:count+=n
        elif op=='abs':count=n*(4 if x.is_complex() else 1)
        elif op=='angle':count=n;note='atan2 counted as one mathematical scalar operation'
        elif op in {'mm','bmm','matmul','mv','dot'}:
            if op=='dot':count=2*size(args[0])
            else:count=2*n*args[0].shape[-1]
        elif op=='einsum':
            if args[0]=='ij,bjhw->bihw':
                count=2*n*args[1][0].shape[1]
                note='dense conditional-matrix multiplication; 1 multiply-add=2 even when matrix values form identity'
            else:kind='unknown'
        elif op=='linear':
            count=2*n*args[1].shape[-1]
            if len(args)>2 and args[2] is not None:count+=n
        elif op in {'addmm','baddbmm','addmv'}:
            count=2*n*args[1].shape[-1]
            beta=kwargs.get('beta',1);alpha=kwargs.get('alpha',1)
            if beta!=0:count+=n*(1+(beta!=1))
            if alpha!=1:count+=n
        elif op in {'convolution','_convolution','conv2d','cudnn_convolution'}:
            weight=args[1];groups=(args[8] if op=='convolution' and len(args)>8 else kwargs.get('groups',1))
            transposed=bool(args[6]) if op in {'convolution','_convolution'} and len(args)>6 else False
            if transposed:kind='unknown'
            else:
                count=2*n*weight.shape[1]*math.prod(weight.shape[2:])
                if op in {'convolution','_convolution','conv2d'} and len(args)>2 and isinstance(args[2],torch.Tensor):count+=n
        elif op in {'native_layer_norm','layer_norm'}:
            dims=args[1];d=math.prod(dims);g=size(x)//d
            weight=args[2] if len(args)>2 else None;bias=args[3] if len(args)>3 else None
            count=6*size(x)+2*g+(size(x) if weight is not None else 0)+(size(x) if bias is not None else 0)
            note='mean D; centered variance 3D; normalize 2D+2; affine per present parameter'
        elif op in {'native_group_norm','group_norm'}:
            if op=='native_group_norm':weight,bias=args[1:3];groups=args[6]
            else:groups=args[1];weight=args[2] if len(args)>2 else None;bias=args[3] if len(args)>3 else None
            g=x.shape[0]*groups
            count=6*size(x)+2*g+(size(x) if weight is not None else 0)+(size(x) if bias is not None else 0)
        elif op=='instance_norm':
            input_stats=bool(args[5]) if len(args)>5 else kwargs.get('use_input_stats',True)
            weight,bias=args[1:3];g=x.shape[0]*x.shape[1]
            count=(6*n+2*g if input_stats else 2*n+2*x.shape[1])+(n if weight is not None else 0)+(n if bias is not None else 0)
            note='instance input statistics computed in eval if track_running_stats=False'
        elif op in {'native_batch_norm','_native_batch_norm_legit','_native_batch_norm_legit_no_training','cudnn_batch_norm','batch_norm'}:
            training=(args[5] if op!='_native_batch_norm_legit_no_training' and len(args)>5 else False)
            if training:kind='unknown'
            else:
                weight,bias=args[1:3]
                count=2*n+2*x.shape[1]+(n if weight is not None else 0)+(n if bias is not None else 0)
                note='eval expression (x-mean)/sqrt(var+eps), optional affine; no training reductions'
        elif op in {'sum','mean','var','var_mean','std','std_mean'}:
            group=n
            if op=='sum':count=size(x)-group
            elif op=='mean':count=size(x)
            elif op in {'var','var_mean'}:count=4*size(x)
            else:count=4*size(x)+group
            note='reduction over all input elements; var includes internal mean, but separate aten.mean counted separately'
        elif op in {'amax','amin','max','min'}:
            compare=max(0,size(x)-n);kind='comparison_selection_not_FLOPs'
        elif op in {'_softmax','softmax','_log_softmax','log_softmax'}:
            dim=int(args[1]);d=x.shape[dim];g=size(x)//d
            count=(4*size(x)-g if 'log' not in op else 4*size(x));compare=size(x)-g
            note='stable softmax: max comparisons separately, shift/exp/sum/div counted; special math=1'
        elif op in {'sigmoid','sigmoid_'}:count=4*n
        elif op=='silu':count=5*n
        elif op=='gelu':count=n*(9 if kwargs.get('approximate','none')=='tanh' or (len(args)>1 and args[1]=='tanh') else 5)
        elif op=='leaky_relu':count=n;compare=n
        elif op=='prelu':count=n;compare=n
        elif op=='softplus':count=4*n;compare=n
        elif op in {'upsample_bilinear2d','_upsample_bilinear2d_aa'}:count=7*n;note='four weighted samples (4 mul+3 add); coordinate/index calculation excluded'
        elif op in {'upsample_nearest2d','_upsample_nearest_exact2d'}:kind='memory_index_control_not_FLOPs'
        elif op in {'adaptive_avg_pool2d','_adaptive_avg_pool2d'}:
            h,w=x.shape[-2:];oh,ow=y.shape[-2:]
            samples=sum(math.ceil((i+1)*h/oh)-math.floor(i*h/oh) for i in range(oh))*sum(math.ceil((i+1)*w/ow)-math.floor(i*w/ow) for i in range(ow))
            count=math.prod(x.shape[:-2])*samples
        elif op=='adaptive_max_pool2d':
            h,w=x.shape[-2:];oh,ow=y.shape[-2:]
            samples=sum(math.ceil((i+1)*h/oh)-math.floor(i*h/oh) for i in range(oh))*sum(math.ceil((i+1)*w/ow)-math.floor(i*w/ow) for i in range(ow))
            compare=math.prod(x.shape[:-2])*samples-n;kind='comparison_selection_not_FLOPs'
        elif op=='avg_pool2d':
            kernel=args[1];kernel=[kernel,kernel] if isinstance(kernel,int) else kernel
            if len(kernel)==1:kernel=kernel*2
            count=n*math.prod(kernel)
        elif op in {'max_pool2d_with_indices','max_pool2d'}:
            kernel=args[1];kernel=[kernel,kernel] if isinstance(kernel,int) else kernel
            compare=n*(math.prod(kernel)-1);kind='comparison_selection_not_FLOPs'
        elif op=='mse_loss':
            count=3*size(x);note='subtract, square, sum/mean; actual forward penalty retained'
        elif op in {'linalg_vector_norm','norm'}:count=2*size(x)
        elif op in {'fft_rfft2','fft_irfft2','fft_fft2','fft_ifft2'}:
            dims=list(kwargs.get('dim',args[2] if len(args)>2 else (-2,-1)))
            norm=kwargs.get('norm',args[3] if len(args)>3 else None)
            inverse=op in {'fft_irfft2','fft_ifft2'}
            full=y if inverse else x
            transform=math.prod(full.shape[d] for d in dims)
            batches=size(full)/transform;factor=5 if op in {'fft_fft2','fft_ifft2'} else 2.5
            count=factor*batches*transform*math.log2(transform)
            normalized=norm=='ortho' or (norm=='forward' and not inverse) or (norm in {None,'backward'} and inverse)
            if normalized:count+=n*(2 if y.is_complex() else 1)
            kind='FFT_THEORETICAL_ESTIMATE';self.fft+=count
            note='real2D transform approx 2.5*N*log2N; complex2D 5*N*log2N; normalization explicit; not cuFFT exact hardware work'
        elif op in {'_fft_r2c','_fft_c2r','_fft_c2c'}:
            dims=list(args[1]);normalization=int(args[2])
            full=y if op=='_fft_c2r' else x
            transform=math.prod(full.shape[d] for d in dims)
            batches=size(full)/transform
            factor=5 if op=='_fft_c2c' else 2.5
            count=factor*batches*transform*math.log2(transform)
            if normalization:count+=n*(2 if y.is_complex() else 1)
            kind='FFT_THEORETICAL_ESTIMATE';self.fft+=count
            note='C2C=5Nlog2N; R2C/C2R=2.5Nlog2N per primitive; ortho scaling added; not exact cuFFT instruction work'
        elif 'scaled_dot_product' in op:
            q,k,v=args[:3];l=q.shape[-2];s=k.shape[-2];d=q.shape[-1];batch=math.prod(q.shape[:-2]);dv=v.shape[-1]
            count=2*batch*l*s*(d+dv)+batch*l*s+batch*l*(4*s-1);compare=batch*l*(s-1)
            note='opaque attention includes QK, scale, stable softmax, AV; no double-counted ATen children'
        else:kind='unknown'
        if kind=='unknown':
            self.unknown.setdefault(str(func),dict(calls=0,inputs=[dict(shape=list(t.shape),dtype=str(t.dtype)) for t in ins[:4]],outputs=[shape(t) for t in out_t[:3]]))['calls']+=1
        row=self.ops.setdefault(str(func),dict(calls=0,FLOPs=0.,comparisons=0,kind=kind,note=note))
        row['calls']+=1;row['FLOPs']+=count;row['comparisons']+=compare
        self.total+=count;self.comparisons+=compare
        return out

    def result(self):
        return dict(version=self.VERSION,FLOPs_expanded_per_image=self.total,GFLOPs_expanded_per_image=self.total/1e9,
                    FFT_estimated_GFLOPs=self.fft/1e9,comparisons_excluded_from_GFLOPs=self.comparisons,
                    unhandled=self.unknown,operators=self.ops,
                    status='UNHANDLED_OPERATORS' if self.unknown else 'EXPANDED_WITH_FFT_ESTIMATE' if self.fft else 'ALL_OBSERVED_ATEN_OPERATORS_CLASSIFIED',
                    convention='batch1; multiply-add=2; bias explicit; special scalar math=1; comparisons/index/memory/integer excluded; normalization/reductions/interpolation included; FFT theoretical estimates')


def inventory():
    rnames={'CMX':'cmx','iAFF':'iaff','Concat':'concat','PAD':'pad','AFF':'aff','ASANet':'asanet','RGB-only':'rgb',
            'SAR-only':'sar','Add':'add','Mean':'mean','ESANet-SE':'esanet_se','PHFNet-AMF':'phfnet_amf','SA-Gate':'sa_gate'}
    snames={'RGB-only':'rgb','SAR-only':'sar','Mean':'mean','Concat':'concat','CMX':'cmx','ASANet':'asanet',
            'SA-Gate':'sa_gate','PAD-Struct':'pad_struct','CMF-MS4':'cmf_ms4'}
    source=json.loads(Path('/mnt/e/ChatGPT/2026-10-17/new-chat/work/gflops_workbook_inspection.json').read_text())
    jobs=[]
    for sheet in source['sheets']:
        swin='Swin-T' in sheet['name']
        for i,row in enumerate(sheet['values'][2:],3):
            name=row[0]
            if name not in (snames if swin else rnames) and not(swin and isinstance(name,str) and name.startswith('PHF')):continue
            method=('phf_amf_iconvgru' if swin and name.startswith('PHF') else (snames if swin else rnames)[name])
            if swin:
                folder=ROOT/'runs/mechanism_v2_train_20261016_172031'/f'{method}_seed2026'
                config=folder/'config.json'
                if not config.exists():config=ROOT/'configs/mechanism_v2/swin_t/pie'/f'{method}_seed2026.yaml'
            else:
                candidates=[]
                for p in (ROOT/'runs').glob('*/**/config.json'):
                    if '_smoke' in str(p) or 'decision_' in str(p):continue
                    try:c=json.loads(p.read_text())
                    except Exception:continue
                    if c.get('method')==method and c.get('seed')==2026 and c.get('epochs')==100 and c.get('dataset')=='PIE-RGB-SAR' and c.get('fusion_stages')==[2] and not c.get('feedback',False) and (p.parent/'best.pt').exists():
                        candidates.append(p)
                if not candidates:raise RuntimeError('Missing matching ResNet config: '+name)
                candidates.sort(key=lambda p:('nine_l3_v1' not in str(p), 'baselines' not in str(p), str(p)))
                config=candidates[0];folder=config.parent
            jobs.append(dict(sheet=sheet['name'],row=i,display=name,method=method,host='swin_t' if swin else 'resnet18',
                             config=str(config),checkpoint=str(folder/'best.pt') if (folder/'best.pt').exists() else None,
                             workbook_parameters_M=row[9] if len(row)>9 else None))
    return jobs


def build_job(job):
    p=Path(job['config']);cfg=yaml.safe_load(p.read_text())
    if job['host']=='resnet18':
        from rsbench.model import BenchmarkModel
        build=copy.deepcopy(cfg);build['pretrained']=False;model=BenchmarkModel(build)
    else:
        from rsbench_mechanism_v2.model import build
        model=build(cfg)
    if job['checkpoint']:
        saved=torch.load(job['checkpoint'],map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'],strict=True)
        del saved
    params=sum(p.numel() for p in model.parameters())
    expected=job['workbook_parameters_M']
    if isinstance(expected,(int,float)) and abs(params/1e6-expected)>.005:
        raise ValueError(f'Parameter mismatch {job["display"]}: {params/1e6} vs workbook {expected}')
    return cfg,model,params


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',action='store_true');parser.add_argument('--only',nargs='*');parser.add_argument('--force',action='store_true');args=parser.parse_args()
    os.chdir(ROOT);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    report=ROOT/'reports/gflops_complete_20261020';report.mkdir(exist_ok=True)
    jobs=inventory();(report/'jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2))
    if args.only:jobs=[j for j in jobs if j['host']+':'+j['method'] in args.only]
    import fcntl
    with (ROOT/'runs/.mechanism_selected10_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in jobs:
            target=report/f'{job["host"]}_{job["method"]}.json'
            if target.exists() and not args.force:continue
            print('START',job['host'],job['display'],flush=True)
            cfg,model,params=build_job(job);model=model.cuda().eval()
            # One real normalized validation pair; no labels enter the FLOPs calculation.
            from rsbench.data import PairedDataset
            opt,sar,_,sample=PairedDataset(cfg['manifests']['val'],cfg,train=False)[0]
            if opt.shape[-2:]!=(256,256):raise ValueError('Expected native 256x256 PIE input')
            opt,sar=opt[None].cuda(),sar[None].cuda()
            with torch.inference_mode():
                reference=model(opt,sar);torch.cuda.synchronize()
                counter=ExpandedCounter()
                with counter:observed=model(opt,sar)
                torch.cuda.synchronize()
                torch.testing.assert_close(observed,reference,rtol=1e-5,atol=1e-6)
                assert observed.shape==(1,6,256,256) and bool(observed.isfinite().all())
            result=dict(job=job,parameters=params,device=torch.cuda.get_device_name(),torch=torch.__version__,
                        GPU_forward=True,FP32=True,TF32=False,batch=1,input_hw=[256,256],sample_id=sample,
                        config_sha256=hashlib.sha256(Path(job['config']).read_bytes()).hexdigest(),
                        checkpoint_status='TRAINED_WEIGHTS' if job['checkpoint'] else 'ARCHITECTURE_ONLY_NOT_TRAINED',
                        counter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**counter.result())
            target.write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print('DONE',job['host'],job['method'],result['GFLOPs_expanded_per_image'],'UNHANDLED',list(counter.unknown),flush=True)
            del model,opt,sar,reference,observed,counter
            gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
