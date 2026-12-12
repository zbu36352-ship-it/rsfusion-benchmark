"""Common checks and timing; mandatory native objectives cannot be dropped."""
import hashlib
import json
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from .registry import method,preflight,ReproductionBlocked


def tensor_output(output):
    if torch.is_tensor(output):return output
    if isinstance(output,dict) and torch.is_tensor(output.get('logits')):return output['logits']
    raise ReproductionBlocked('Native output adapter must explicitly identify logits/log-probabilities; no implicit averaging of heads')


def validate_output(config,output,batch):
    spec=method(config['method']);value=tensor_output(output)
    expected=2 if spec.task=='patch_classification' else 4
    if value.ndim!=expected:raise ValueError(f'{spec.id} expects {expected}D output; got {tuple(value.shape)}')
    if value.shape[0]!=batch or not torch.isfinite(value).all():raise ValueError('Invalid native output')
    params=config.get('model',{})
    classes=params.get('num_classes',params.get('classes',params.get('native_kwargs',{}).get('num_classes')))
    if classes is not None and value.shape[1]!=classes:raise ValueError('Native output class count differs from configuration')
    if expected==4 and config.get('expected_output_hw') and list(value.shape[-2:])!=config['expected_output_hw']:
        raise ValueError('Dense output resolution differs from the declared task contract')
    return value


def objective(config,model,inputs,target,output=None):
    spec=method(config['method'])
    if hasattr(model,'loss'):
        result=model.loss(*inputs,target)
        if not torch.is_tensor(result) or result.ndim!=0:raise ReproductionBlocked('model.loss must return scalar sum of all mandatory weighted losses')
        return result
    if spec.loss_kind=='native':raise ReproductionBlocked(spec.id+' requires its native training objective; generic CE is forbidden')
    output=tensor_output(model(*inputs) if output is None else output)
    ignore=config.get('loss',{}).get('ignore_index',spec.ignore_index)
    if ignore!=spec.ignore_index and not config.get('loss',{}).get('declared_label_mapping'):
        raise ReproductionBlocked('Changing native ignore_index requires explicit documented label mapping')
    if spec.loss_kind=='nll':return F.nll_loss(output,target,ignore_index=ignore)
    return F.cross_entropy(output,target,ignore_index=ignore)


def load_trained_checkpoint(model,record):
    path=Path(record['path']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ReproductionBlocked('Trained checkpoint SHA256 mismatch')
    payload=torch.load(path,map_location='cpu',weights_only=False)
    key=record.get('state_key')
    state=payload[key] if key else payload
    model.load_state_dict(state,strict=True)


def profile(config,model,inputs,warmup=20,repeats=100):
    if config.get('purpose')!='benchmark':raise ReproductionBlocked('Graph-check inputs/random weights cannot create benchmark performance records')
    report=preflight(config)
    if report['blockers']:raise ReproductionBlocked('; '.join(report['blockers']))
    load_trained_checkpoint(model,config['checkpoint'])
    if warmup<1 or repeats<2:raise ValueError('Positive warmup and repeated measurements required')
    model.eval();device=inputs[0].device
    if device.type!='cuda':raise ReproductionBlocked('GPU benchmark requires CUDA; CPU graph checks are separate')
    if any(x.device!=device for x in inputs):raise ValueError('Inputs must share device')
    amp=bool(config.get('amp',False))
    durations=[]
    with torch.inference_mode(),torch.autocast('cuda',enabled=amp):
        for _ in range(warmup):model(*inputs)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();baseline=torch.cuda.memory_allocated()
        for _ in range(repeats):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();model(*inputs);b.record();b.synchronize();durations.append(a.elapsed_time(b))
    ordered=sorted(durations)
    return {'scope':'full native forward; resident inputs, excludes loader/H2D; per-request CUDA-event measurement',
      'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
      'batch':inputs[0].shape[0],'input_shapes':[list(x.shape) for x in inputs],'amp':amp,
      'mean_ms':sum(durations)/len(durations),'median_ms':ordered[len(ordered)//2],
      'p95_ms':ordered[min(len(ordered)-1,int(.95*len(ordered)))],
      'images_per_second':inputs[0].shape[0]*len(durations)*1000/sum(durations),
      'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
      'incremental_peak_MiB':(torch.cuda.max_memory_allocated()-baseline)/2**20,
      'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'samples_ms':durations}
