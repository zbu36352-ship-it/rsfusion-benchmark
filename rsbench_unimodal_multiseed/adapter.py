"""Process-local integration; existing running experiments and sources stay intact."""
from pathlib import Path
import copy
from .model import PROTOCOL, SingleModalModel, validate_config, build
ROOT=Path(__file__).resolve().parents[1]

def install():
    from rsbench_innovation import runtime,model,flops
    if getattr(runtime,'_unimodal_multiseed_installed',False):
        return runtime
    original_validate=runtime.validate
    original_build=model.build
    original_prepare=runtime._prepare_training
    original_source=runtime.source_lock
    original_scopes=flops.module_scopes
    original_loader=runtime.make_loader
    def selected(cfg):
        return cfg.get('protocol_version')==PROTOCOL
    def validate(cfg):
        return validate_config(cfg) if selected(cfg) else original_validate(cfg)
    def dispatch(cfg):
        return build(cfg) if selected(cfg) else original_build(cfg)
    def prepare(cfg,pilot,skip_pilot=False):
        if not selected(cfg):
            return original_prepare(cfg,pilot,skip_pilot)
        validate_config(cfg)
        if cfg['purpose']!='benchmark':
            raise ValueError('Training requires benchmark config')
        if skip_pilot:
            expected={'authorization':'explicit_user_request',
                      'scope':'UNIMODAL_SEED101_104_BATCH16_V1',
                      'reason':'User requested seed101,102,103,104 for five serial unimodal experiments with pilot skipped.'}
            if pilot or cfg.get('recipe_status')!='USER_WAIVED_PILOT' or cfg.get('pilot_waiver')!=expected:
                raise ValueError('Explicit unimodal skip-pilot configuration required')
            if 'pilot_receipt' in cfg or 'pilot_epochs' in cfg:
                raise ValueError('Skip-pilot run cannot inherit pilot evidence')
            return cfg['epochs']
        if pilot:
            return 1
        if cfg.get('recipe_status')!='LOCKED':
            raise ValueError('A completed pilot receipt is required; use the unimodal launcher')
        runtime.validate_pilot_receipt(cfg)
        return cfg['epochs']
    def make_loader(cfg,split,epoch=0):
        if not selected(cfg):
            return original_loader(cfg,split,epoch)
        import torch
        from torch.utils.data import DataLoader
        from rsbench_unimodal.data import SingleModalDataset
        dataset=runtime.EpochDataset(SingleModalDataset(cfg['manifests'][split],cfg,split=='train'),cfg['seed'],epoch=epoch)
        generator=torch.Generator().manual_seed(cfg['seed']+7919*epoch+(0 if split=='train' else 1000000))
        return DataLoader(dataset,batch_size=cfg['microbatch'] if split=='train' else cfg['eval_batch_size'],
            shuffle=split=='train',num_workers=cfg['workers'],drop_last=split=='train',
            generator=generator,persistent_workers=False,pin_memory=torch.cuda.is_available())
    def source_lock():
        lock=copy.deepcopy(original_source())
        paths=list((ROOT/'rsbench_unimodal_multiseed').glob('*.py'))+[ROOT/'tools/unimodal_multiseed_benchmark.py',ROOT/'rsbench_unimodal/data.py']
        lock['external_host_source']['unimodal']={str(p.relative_to(ROOT)):runtime.file_sha(p) for p in sorted(paths)}
        lock['sha256']=runtime.digest({k:v for k,v in lock.items() if k!='sha256'})
        return lock
    from contextlib import contextmanager
    @contextmanager
    def scopes(instance,counter):
        if not isinstance(instance,SingleModalModel):
            with original_scopes(instance,counter):
                yield
            return
        # The shared counter excludes encoder/head arithmetic from fusion cost.
        # A single encoder needs the same exclusion as dual `encoders`.
        handles=[]
        owners={id(module):(group,group+('.'+name if name else ''))
                for group,root in [('encoders',instance.encoder),('head',instance.head)]
                for name,module in root.named_modules()}
        def pre(module,args):counter.stack.append(owners[id(module)])
        def post(module,args,out):counter.stack.pop()
        try:
            for module in instance.modules():
                if id(module) in owners:
                    handles.append(module.register_forward_pre_hook(pre))
                    handles.append(module.register_forward_hook(post,always_call=True))
            yield
        finally:
            for handle in handles:handle.remove()
            counter.stack.clear()
    flops.module_scopes=scopes
    runtime.validate=validate
    model.build=dispatch
    runtime._prepare_training=prepare
    runtime.make_loader=make_loader
    runtime.source_lock=source_lock
    runtime._unimodal_multiseed_installed=True
    return runtime
