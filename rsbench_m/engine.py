"""Task-aware accuracy/epoch contracts around unmodified native graphs.

The caller supplies author optimizer/scheduler/data transforms. This engine
does not invent a shared training recipe for heterogeneous methods.
"""
from dataclasses import dataclass
import torch
from .registry import method,ReproductionBlocked
from .protocol import tensor_output,validate_output,objective


def comparison_signature(config):
    """Rank only matching tasks/data/observations/pretraining and metric scope."""
    keys=('task','dataset_sha256','split_protocol_sha256','input_modalities','input_resolution',
          'pretraining_budget_group','label_mapping_sha256','metric_scope')
    missing=[k for k in keys if k not in config]
    if missing:raise ValueError('Comparison identity incomplete: '+','.join(missing))
    import json
    return json.dumps({k:config[k] for k in keys},sort_keys=True)


@dataclass
class Batch:
    inputs:tuple
    target:torch.Tensor
    ids:tuple=()


class Confusion:
    def __init__(self,classes,ignore_index):
        self.classes=classes;self.ignore_index=ignore_index
        self.matrix=torch.zeros(classes,classes,dtype=torch.int64)
    def update(self,logits,target):
        prediction=logits.argmax(1)
        if prediction.shape!=target.shape:raise ValueError('Native prediction and ground-truth spatial/patch shapes differ')
        y=target.detach().cpu().reshape(-1);p=prediction.detach().cpu().reshape(-1)
        valid=y!=self.ignore_index;y,p=y[valid],p[valid]
        if ((y<0)|(y>=self.classes)).any():raise ValueError('Unmapped labels; no silent label conversion')
        self.matrix+=torch.bincount(y*self.classes+p,minlength=self.classes**2).reshape(self.classes,self.classes)
    def compute(self):
        m=self.matrix.double();tp=m.diag();support=m.sum(1);predicted=m.sum(0);union=support+predicted-tp
        valid=union>0
        if not valid.any():raise ValueError('No labeled evaluation pixels/patches')
        iou=tp/union.clamp_min(1);f1=2*tp/(support+predicted).clamp_min(1)
        return {'mIoU':float(iou[valid].mean()),'mF1':float(f1[valid].mean()),
                'OA':float(tp.sum()/m.sum()),'class_IoU':[float(iou[i]) if valid[i] else None for i in range(self.classes)],
                'confusion_matrix':self.matrix.tolist(),'macro_policy':'union-positive classes; explicit ignore_index'}


def evaluate(config,model,batches):
    spec=method(config['method']);ignore=config.get('loss',{}).get('ignore_index',spec.ignore_index)
    if ignore!=spec.ignore_index and not config.get('loss',{}).get('declared_label_mapping'):
        raise ReproductionBlocked('Evaluation ignore mapping differs from native objective without a declared mapping')
    classes=config['num_classes'];metrics=Confusion(classes,ignore);model.eval();samples=0
    device=next(model.parameters()).device
    with torch.inference_mode(),torch.autocast(device.type,enabled=bool(config.get('amp',False))):
        for batch in batches:
            if not isinstance(batch,Batch):raise TypeError('Native data adapter must return rsbench_m.engine.Batch')
            inputs=tuple(x.to(device) for x in batch.inputs);target=batch.target.to(device)
            logits=validate_output(config,model(*inputs),inputs[0].shape[0])
            metrics.update(logits,target);samples+=len(target)
    return {'method':spec.id,'task':spec.task,'samples':samples,**metrics.compute()}


def train_epoch(config,model,batches,optimizer,scheduler=None,scaler=None,native_training_step=None):
    """Train only using explicitly supplied author components and weighted loss.

    native_training_step is required for methods with external training mechanics
    such as MoBaNet's masking/hard-pixel auxiliary supervision. It must implement
    those operations, not merely call a model and return generic CE.
    """
    spec=method(config['method'])
    if spec.id in {'mobanet','m2_dino','m3amba','msfmamba','mcf_mamba','mfnet'} and native_training_step is None:
        raise ReproductionBlocked(spec.id+' requires its audited native training-step adapter')
    model.train();device=next(model.parameters()).device;steps=skipped=0;total=0.0
    for batch in batches:
        if not isinstance(batch,Batch):raise TypeError('Native data adapter must return Batch')
        inputs=tuple(x.to(device) for x in batch.inputs);target=batch.target.to(device);optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type,enabled=bool(config.get('amp',False))):
            loss=(native_training_step(model,inputs,target) if native_training_step else objective(config,model,inputs,target))
        if not torch.is_tensor(loss) or loss.ndim!=0 or not torch.isfinite(loss):raise ValueError('Native objective must be finite scalar')
        if scaler is None:
            loss.backward()
            if config.get('grad_clip') is not None:torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'])
            optimizer.step();did_step=True
        else:
            scale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(optimizer)
            if config.get('grad_clip') is not None:torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'])
            scaler.step(optimizer);scaler.update();did_step=scaler.get_scale()>=scale
        if did_step:
            steps+=1
            if scheduler is not None:scheduler.step()
        else:skipped+=1
        total+=float(loss.detach())
    return {'loss_sum':total,'optimizer_steps':steps,'amp_skipped_updates':skipped,'scope':'Caller-supplied native optimizer/schedule/preprocessing and objective'}
