"""FMA2 mathematical-work formulas. Unsupported operators never become zero."""
import collections
import hashlib
import json
import math
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

PROTOCOL = 'UNIFIED_INFERENCE_FMA2_V1_20261021'
FORMULA_REVISION = 'INNOVATION_FORMULA_APPENDIX_V1_20261024'


def tensors(value):
    return [v for v in tree_flatten(value)[0] if isinstance(v, torch.Tensor)]


def floating(x):
    return isinstance(x, torch.Tensor) and (x.is_floating_point() or x.is_complex())


def spec(x):
    return {'shape': list(x.shape), 'dtype': str(x.dtype)}


def coordinate_work(oh, ow, align):
    # align_corners=True, output length=1 uses the constant coordinate zero.
    axes = [v for v in (oh, ow) if not (align and v == 1)]
    return sum((2 if align else 4)*v+1 for v in axes)


class Counter(TorchDispatchMode):
    ZERO = set('view _unsafe_view reshape reshape_as flatten squeeze squeeze_ unsqueeze unsqueeze_ permute transpose t contiguous clone detach detach_ alias slice select split split_with_sizes unbind chunk expand expand_as repeat cat concat stack roll flip unfold as_strided as_strided_ empty empty_like empty_strided new_empty new_empty_strided new_zeros new_full zeros zeros_like ones ones_like full full_like copy_ _to_copy to type_as lift_fresh lift_fresh_copy fill_ zero_ constant_pad_nd reflection_pad2d replication_pad2d index index_put_ index_select gather scatter_ scatter masked_fill masked_fill_ where is_contiguous resolve_conj resolve_neg _conj conj real imag view_as_real view_as_complex complex meshgrid arange scalar_tensor dropout native_dropout _local_scalar_dense item isfinite isnan isinf any all bitwise_and bitwise_or bitwise_not logical_and logical_or logical_not pad broadcast_tensors fft_fftshift fft_ifftshift round floor ceil trunc sign sgn argmax argmin sort topk'.split())
    COMPARE = set('gt ge lt le eq ne maximum minimum clamp clamp_ clamp_min clamp_max relu relu_ hardtanh hardtanh_ threshold amax amin max min max_pool2d_with_indices max_pool2d adaptive_max_pool2d'.split())
    ELEMENT = set('add add_ sub sub_ rsub mul mul_ div div_ true_divide neg negative reciprocal sqrt exp exp_ exp2 expm1 log log2 log10 log1p sin cos tan atan atan2 acos asin tanh erf erfc digamma lgamma'.split())

    def __init__(self, exclude_auxiliary_mse=False, count_groups=None):
        super().__init__()
        self.rows = {}
        self.count_groups = frozenset(count_groups) if count_groups is not None else None
        self.stack = []
        self.suppressed = 0
        self.loss_tensors = []
        self.loss_ids = set()
        self.exclude_auxiliary_mse = exclude_auxiliary_mse

    def record(self, name, inputs, outputs, flops, rule, status='FORMULA', group=None):
        group = group or (self.stack[-1][0] if self.stack else 'fusion')
        if self.count_groups is not None and group not in self.count_groups:return
        module = self.stack[-1][1] if self.stack else 'fusion.forward_features'
        entry = {'operator': name, 'group': group, 'module': module,
                 'inputs': inputs, 'outputs': outputs, 'rule': rule, 'status': status}
        key = json.dumps(entry, sort_keys=True)
        row = self.rows.setdefault(key, {**entry, 'calls': 0, 'FLOPs': 0.})
        row['calls'] += 1
        row['FLOPs'] += float(flops)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        group = self.stack[-1][0] if self.stack else 'fusion'
        if self.suppressed or (self.count_groups is not None and group not in self.count_groups):
            return out
        op = func._schema.name.split('::')[-1]
        ins, outs = tensors((args, kwargs)), tensors(out)
        # Dispatcher elides optional arguments equal to schema defaults.
        args = tuple(args)+tuple(kwargs.get(a.name,a.default_value) for a in func._schema.arguments[len(args):])
        x, y = (ins[0] if ins else None), (outs[0] if outs else None)
        n = y.numel() if y is not None else 0
        e = x.numel() if x is not None else 0
        f, status, rule = 0., 'FORMULA', op
        # The scalar auxiliary-loss branch is excluded, including its descendants.
        loss = (self.exclude_auxiliary_mse and op == 'mse_loss') or (any(id(t) in self.loss_ids for t in ins) and all(t.numel() == 1 for t in outs))
        if loss:
            for t in outs:
                self.loss_ids.add(id(t)); self.loss_tensors.append(t)
            status, rule = 'EXCLUDED', 'auxiliary MSE and scalar loss-only descendants'
        elif not any(floating(t) for t in ins+outs):
            status, rule = 'EXCLUDED', 'integer/boolean'
        elif op in self.ZERO:
            if op in {'index_put_', 'scatter', 'scatter_'} and (kwargs.get('accumulate', False) or (len(args)>3 and args[-1] is True)):
                status, rule = 'UNSUPPORTED', 'accumulating index operation requires explicit arithmetic rule'
            else:
                status, rule = 'EXCLUDED', 'memory/index/shape/control/rounding'
        elif op in self.COMPARE:
            status, rule = 'EXCLUDED', 'comparison/selection'
        elif op in self.ELEMENT:
            f = n
            is_complex = (x is not None and x.is_complex()) or (y is not None and y.is_complex())
            if is_complex:
                if op in {'add','add_','sub','sub_','rsub','neg','negative','reciprocal'}:
                    f = (11 if op == 'reciprocal' else 2)*n
                elif op in {'mul','mul_'}:
                    complex_count = sum(t.is_complex() for t in ins) + sum(isinstance(a, complex) for a in args)
                    f = (6 if complex_count >= 2 else 2)*n
                elif op in {'div','div_','true_divide'}:
                    denominator_complex = len(args)>1 and (isinstance(args[1], complex) or isinstance(args[1],torch.Tensor) and args[1].is_complex())
                    f = (11 if denominator_complex else 2)*n
                elif op in {'exp','exp_'}:
                    f = 5*n
                else:
                    status = 'UNSUPPORTED'
            if op in {'add','add_','sub','sub_'} and kwargs.get('alpha',1) != 1:
                f += n*(2 if is_complex else 1)
            rule = 'elementwise expanded arithmetic; scalar math=1'
        elif op in {'rsqrt','rsqrt_'}:
            f, rule = 2*n, 'sqrt + reciprocal'
        elif op in {'pow','pow_','square'}:
            power = 2 if op == 'square' else args[1] if len(args)>1 else kwargs.get('exponent')
            if isinstance(power,(int,float)) and float(power).is_integer():
                p = abs(int(power))
                multiplications = p.bit_length()-1+p.bit_count()-1 if p else 0
                f = n*(multiplications+(power<0))
                rule = 'integer exponent binary exponentiation + negative reciprocal'
            else:
                f, rule = n, 'real noninteger power=one scalar function'
            if x is not None and x.is_complex(): status = 'UNSUPPORTED'
        elif op == 'abs':
            f, rule = (4 if x.is_complex() else 1)*n, 'complex sqrt(re^2+im^2) / real abs'
        elif op == 'angle':
            f, rule = n, 'atan2=one scalar function'
        elif op == 'conj_physical':
            f, rule = n if x.is_complex() else 0, 'one imaginary negation'
        elif op == 'polar':
            f, rule = 4*n, 'sin + cos + two real multiplies'
        elif op in {'mm','bmm','matmul','mv','dot'}:
            f = (8 if x.is_complex() else 2)*n*x.shape[-1]
            rule = 'FMA2 dot product (complex MAC=8)'
        elif op == 'einsum':
            equation = args[0].replace(' ','')
            if '->' in equation and '...' not in equation:
                left,right = equation.split('->'); terms=left.split(','); operands=args[1]
                if len(terms)==2 and all(len(set(term))==len(term) for term in terms):
                    dimensions={}
                    for term,t in zip(terms,operands):
                        for axis,width in zip(term,t.shape):dimensions[axis]=max(dimensions.get(axis,1),width)
                    reduced=set(left.replace(',',''))-set(right)
                    if all(axis in terms[0] and axis in terms[1] for axis in reduced):
                        f=n*((8 if x.is_complex() else 2)*math.prod(dimensions[a] for a in reduced) if reduced else (6 if x.is_complex() else 1))
                        rule='binary einsum FMA2 contraction; multiply-only outer/Hadamard product when no reduction'
                    else:status='UNSUPPORTED'
                else:status='UNSUPPORTED'
            else:status='UNSUPPORTED'
        elif op == 'linear':
            f = 2*n*args[1].shape[-1]+(n if len(args)>2 and args[2] is not None else 0)
            rule = '2*output_elements*input_features + bias'
        elif op in {'addmm','baddbmm','addmv'}:
            alpha, beta = kwargs.get('alpha',1), kwargs.get('beta',1)
            f = (2*n*args[1].shape[-1]+n*(alpha!=1) if alpha!=0 else 0)+(n*(1+(beta!=1)) if beta!=0 else 0)
            rule = 'FMA2 matrix product + explicit alpha/beta and accumulation'
        elif op in {'conv_transpose1d','conv_transpose2d','conv_transpose3d'}:
            weight=args[1]
            f=2*e*weight.shape[1]*math.prod(weight.shape[2:])
            if args[2] is not None:f+=n
            rule='transposed-convolution input-element kernel FMA2 plus explicit output bias'
            if x.is_complex():status='UNSUPPORTED'
        elif op in {'convolution','_convolution','conv1d','conv2d','cudnn_convolution'}:
            w = args[1]
            transposed = bool(args[6]) if op in {'convolution','_convolution'} else False
            if transposed:
                groups = args[8]
                f = 2*e*(w.shape[1])*math.prod(w.shape[2:])
                rule = 'transposed convolution input-element kernel FMA2, including boundary taps'
            else:
                f = 2*n*w.shape[1]*math.prod(w.shape[2:])
                rule = 'grouped convolution FMA2; weight dimension includes groups'
            if op != 'cudnn_convolution' and len(args)>2 and isinstance(args[2],torch.Tensor): f += n
            if x.is_complex(): status = 'UNSUPPORTED'
        elif op in {'native_layer_norm','layer_norm','native_group_norm','group_norm'}:
            if 'layer' in op:
                r = e//math.prod(args[1]); weight,bias = args[2:4]
            elif op == 'native_group_norm':
                weight,bias = args[1:3]; r = x.shape[0]*args[6]
            else:
                r = x.shape[0]*args[1]; weight,bias = args[2:4]
            f = 5*e+3*r+e*(weight is not None)+e*(bias is not None)
            rule = 'centered variance with reused centered values: 5E+3R+affine'
        elif op in {'native_batch_norm','_native_batch_norm_legit','_native_batch_norm_legit_no_training','cudnn_batch_norm','batch_norm'}:
            training = args[5] if op != '_native_batch_norm_legit_no_training' and len(args)>5 else False
            if training:
                status, rule = 'UNSUPPORTED', 'training BatchNorm forbidden in inference measurement'
            else:
                weight,bias = args[1:3]; c = x.shape[1]
                f = 2*e+3*c+c*(weight is not None)+c*(bias is not None)
                rule = 'eval BN a*x+b reference: 2E+3C+gamma*C+beta*C'
        elif op == 'instance_norm':
            weight,bias=args[1:3];input_stats=bool(args[5]);c=x.shape[1]
            f=(5*e+3*x.shape[0]*c+e*(weight is not None)+e*(bias is not None)) if input_stats else (2*e+3*c+c*(weight is not None)+c*(bias is not None))
            rule='input-stat IN:5E+3BC+affine; running-stat IN:eval BN formula'
        elif op == 'rms_norm':
            r=e//math.prod(args[1]);weight=args[2]
            f=3*e+3*r+e*(weight is not None)
            rule='RMS reference:3E+3R+gamma'
        elif op in {'hardsigmoid','hardsigmoid_','hardswish','hardswish_'}:
            f=(2 if op.startswith('hardsigmoid') else 3)*e
            rule='hard sigmoid:add3, clamp(selection0), divide6=2E; hard swish adds multiply=3E'
        elif op == 'l1_loss':
            reduction=int(args[2])
            f=2*e if reduction==0 else 3*e if reduction==1 else 3*e-1
            rule='absolute error:sub+abs=2E; sum+mean division yields3E'
        elif op == 'mse_loss':
            reduction=int(args[2])
            f=2*e if reduction==0 else 3*e if reduction==1 else 3*e-1
            rule='prediction arithmetic MSE; only explicitly marked auxiliary loss is excluded'
        elif op == 'logsumexp':
            f,rule=3*e+n,'stable logsumexp: subtract max E + exp E + sum E-R + log R + restore max R; comparisons excluded'
        elif op in {'sum','mean','var','var_mean','std','std_mean'}:
            f = e-n if op == 'sum' else e if op == 'mean' else 4*e+(n if op.startswith('std') else 0)
            rule = 'sum:E-R; mean:E; centered variance:4E; std:+R sqrt'
        elif op == 'cumsum':
            f, rule = e-e//x.shape[args[1]], 'q-1 additions per cumulative vector'
        elif op in {'scatter_add','scatter_add_','index_add','index_add_'}:
            source = args[3]; f = source.numel()
            if op.startswith('index_add') and kwargs.get('alpha',1)!=1: f += source.numel()
            rule = 'one floating addition per source update, plus nonunit alpha'
        elif op in {'_softmax','softmax','_log_softmax','log_softmax'}:
            r = e//x.shape[int(args[1])]
            f = 4*e if 'log' in op else 4*e-r
            rule = 'stable softmax:4E-R; log-softmax:4E; max comparison excluded'
        elif op in {'sigmoid','sigmoid_','silu','silu_','gelu','leaky_relu','leaky_relu_','prelu','_prelu_kernel','softplus'}:
            if op.startswith('sigmoid'): f = 4*n
            elif op.startswith('silu'): f = 5*n
            elif op == 'gelu': f = n*(9 if kwargs.get('approximate', args[1] if len(args)>1 else 'none')=='tanh' else 5)
            elif op == 'softplus':
                beta = args[1] if len(args)>1 else kwargs.get('beta',1)
                f = n*(2+2*(beta!=1))
            else: f = n
            rule = 'declared activation expansion; comparisons excluded'
        elif op == 'upsample_bicubic2d':
            oh,ow=y.shape[-2:];align=bool(args[2])
            f=35*n+48*x.shape[0]*oh*ow+coordinate_work(oh,ow,align)
            status,rule='THEORETICAL_ESTIMATE','separable 4-tap cubic: five dot4=35E; eight Horner cubic weights(3mul+3add)=48BHW; shared coordinates; comparisons excluded'
        elif op == 'upsample_linear1d':
            out_length=y.shape[-1];align=bool(args[2])
            coords=0 if align and out_length==1 else (2 if align else 4)*out_length+1
            f,rule=3*n+2*x.shape[0]*out_length+coords,'two-tap interpolation3E +2BO weights + shared-coordinate arithmetic'
        elif op == 'upsample_bilinear2d':
            oh,ow = y.shape[-2:]; align = bool(args[2])
            f = 7*n+6*x.shape[0]*oh*ow+coordinate_work(oh,ow,align)
            rule = '7E + 6B*Ho*Wo weights + shared-coordinate arithmetic'
        elif op in {'upsample_nearest2d','_upsample_nearest_exact2d'}:
            status, rule = 'EXCLUDED', 'nearest sample selection'
        elif op in {'grid_sampler_2d','grid_sampler'}:
            mode,padding,align = args[2:5]
            if mode == 1:
                status, rule = 'EXCLUDED', 'nearest grid sample selection'
            elif mode == 0 and padding in (0,1):
                p = y.shape[0]*y.shape[-2]*y.shape[-1]
                f, rule = 7*n+6*p+(6 if align else 8)*p+2, 'bilinear grid sample weighted sum + weights + per-grid coordinates'
            else: status, rule = 'UNSUPPORTED', 'bicubic/reflection grid sampler needs separate rule'
        elif op in {'adaptive_avg_pool2d','_adaptive_avg_pool2d'}:
            h,w = x.shape[-2:]; oh,ow = y.shape[-2:]
            taps = math.prod(sum(math.ceil((i+1)*a/b)-math.floor(i*a/b) for i in range(b)) for a,b in ((h,oh),(w,ow)))
            f, rule = math.prod(x.shape[:-2])*taps, 'sum(q-1)+divide(1) over exact overlapping adaptive windows'
        elif op == 'dropout_':
            if bool(args[2]):status,rule='UNSUPPORTED','training dropout must not enter inference accounting'
            else:status,rule='EXCLUDED','eval dropout identity'
        elif op == 'avg_pool1d':
            def single(v):return v if isinstance(v,int) else v[0]
            k=single(args[1]);stride=single(args[2] or args[1]);padding=single(args[3])
            length=x.shape[-1];out_length=y.shape[-1]
            taps=sum(max(0,min(i*stride-padding+k,length)-max(i*stride-padding,0)) for i in range(out_length))
            f,rule=math.prod(x.shape[:-1])*taps,'exact valid-window sum(q-1)+divide(1) per 1D average window'
        elif op == 'avg_pool2d':
            def pair(v):
                return (v,v) if isinstance(v,int) else tuple(v)*2 if len(v)==1 else tuple(v)
            kh,kw = pair(args[1]); sh,sw = pair(args[2] or args[1]); ph,pw = pair(args[3] if len(args)>3 else 0)
            h,w = x.shape[-2:]; oh,ow = y.shape[-2:]
            # Explicit reference computes valid samples; padding carries no floating additions.
            taps = sum(max(0,min(i*sh-ph+kh,h)-max(i*sh-ph,0)) for i in range(oh))*sum(max(0,min(j*sw-pw+kw,w)-max(j*sw-pw,0)) for j in range(ow))
            f, rule = math.prod(x.shape[:-2])*taps, 'valid-window sum(q-1) plus divisor, including configured padding denominator'
        elif op in {'linalg_vector_norm','norm'}:
            order = args[1] if len(args)>1 else kwargs.get('ord',2)
            if order in (2,2.,'fro'): f = 2*e; rule = 'squares + sum + sqrt =2E'
            elif order == 1: f = 2*e-n; rule = 'abs + sum'
            elif order in (float('inf'),-float('inf')): f = e; rule = 'abs; max/min comparison excluded'
            else: status = 'UNSUPPORTED'
        elif op in {'fft_fft','fft_ifft','fft_rfft','fft_irfft','fft_fft2','fft_ifft2','fft_rfft2','fft_irfft2','fft_fftn','fft_ifftn','fft_rfftn','fft_irfftn'}:
            inverse = 'ifft' in op or 'irfft' in op
            real = 'rfft' in op
            dims = args[2]
            dims = [dims] if isinstance(dims,int) else list(dims) if dims is not None else list(range(x.ndim))
            requested = args[1]
            lengths = [requested] if isinstance(requested,int) else list(requested) if requested is not None else None
            if lengths is None:
                lengths = [y.shape[d] if inverse or not real else x.shape[d] for d in dims]
            lengths = [x.shape[d] if length == -1 else length for d,length in zip(dims,lengths)]
            length = math.prod(lengths)
            batches = math.prod(x.shape[i] for i in range(x.ndim) if i not in {d%x.ndim for d in dims})
            f = (2.5 if real else 5)*batches*length*math.log2(length)
            norm = args[3]
            if norm=='ortho' or norm=='forward' and not inverse or norm in (None,'backward') and inverse:
                f += n*(2 if y.is_complex() else 1)
            status, rule = 'THEORETICAL_ESTIMATE', 'public FFT composite: C2C=5Nlog2N; real=2.5Nlog2N; explicit normalization; no child recount'
        elif op in {'_fft_r2c','_fft_c2r','_fft_c2c'}:
            dims,normalization = list(args[1]),int(args[2])
            full = y if op == '_fft_c2r' else x
            length = math.prod(full.shape[d] for d in dims)
            f = (5 if op == '_fft_c2c' else 2.5)*full.numel()*math.log2(length)
            if normalization: f += n*(2 if y.is_complex() else 1)
            status, rule = 'THEORETICAL_ESTIMATE', 'FFT per actual primitive: C2C=5Nlog2N; real=2.5Nlog2N; explicit output scaling'
        elif 'scaled_dot_product' in op:
            q,k,v = args[:3]; b = math.prod(q.shape[:-2]); l,s = q.shape[-2],k.shape[-2]
            f = 2*b*l*s*(q.shape[-1]+v.shape[-1])+b*l*s+b*l*(4*s-1)
            mask = args[3] if len(args)>3 and isinstance(args[3],torch.Tensor) else kwargs.get('attn_mask')
            if floating(mask): f += b*l*s
            status, rule = 'REFERENCE_EXPANSION', 'opaque SDPA: QK + scale + softmax + AV + floating mask; no child recount'
        else:
            status, rule = 'UNSUPPORTED', 'no approved rule'
        self.record(str(func), [spec(t) for t in ins], [spec(t) for t in outs], f, rule, status)
        return out

    def result(self, batch=1):
        rows = list(self.rows.values())
        unknown = [r for r in rows if r['status']=='UNSUPPORTED']
        totals = {g:sum(r['FLOPs'] for r in rows if r['group']==g) for g in ('encoders','fusion','head','other')}
        complete = not unknown
        if self.count_groups == frozenset({'fusion'}):
            fusion_flops=sum(r['FLOPs'] for r in rows)
            return {
                'protocol':PROTOCOL,'formula_revision':FORMULA_REVISION,
                'formula_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'measurement_scope':'fusion_only',
                'status':'COMPLETE_WITH_DECLARED_ESTIMATES' if complete else 'INCOMPLETE_UNSUPPORTED_OPERATORS',
                'GFLOPs_fusion':fusion_flops/(batch*1e9) if complete else None,
                'classified_partial_FLOPs_fusion':fusion_flops,
                'unsupported_count':len(unknown),'unsupported':unknown,'operator_ledger':rows,
                'batch':batch,'unit':'fusion GFLOPs per image pair',
                'convention':'FMA=2; bias explicit; scalar special function=1; comparisons/memory/integer=0; auxiliary losses excluded',
            }
        return {
            'protocol': PROTOCOL, 'formula_revision': FORMULA_REVISION,
            'formula_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'status': 'COMPLETE_WITH_DECLARED_ESTIMATES' if complete else 'INCOMPLETE_UNSUPPORTED_OPERATORS',
            'GFLOPs_model': sum(totals.values())/(batch*1e9) if complete else None,
            'GFLOPs_fusion': totals['fusion']/(batch*1e9) if complete else None,
            'GFLOPs_by_group': {g:f/(batch*1e9) for g,f in totals.items()} if complete else None,
            'classified_partial_FLOPs': totals, 'unsupported_count': len(unknown), 'unsupported': unknown,
            'operator_ledger': rows, 'batch': batch, 'unit': 'GFLOPs per image pair',
            'convention': 'FMA=2; bias explicit; scalar special function=1; comparisons/memory/integer=0; auxiliary losses excluded',
        }
