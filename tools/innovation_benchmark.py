#!/usr/bin/env python3
"""Fusion innovations with a standard dual encoder and the exact common FPN64.

Check validates structure and gradients, never published accuracy reproduction.
Training is explicit and retains existing audited split/checkpoint runtime.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,yaml
from rsbench_innovation import runtime
from rsbench_innovation.model import METHODS,BASELINES,PROTOCOL,validate_config,swin_methods

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ('list','check','train','profile','flops'):g.add_argument('--'+flag,action='store_true')
    p.add_argument('--config',type=Path);p.add_argument('--device',default='cpu')
    for flag in ('real-batch','backward','pilot'):p.add_argument('--'+flag,action='store_true')
    p.add_argument('--amp-step', action='store_true', help='Check one real effective batch and CUDA AMP optimizer update')
    for flag in ('run-dir','resume','checkpoint','receipt','output'):p.add_argument('--'+flag,type=Path)
    p.add_argument('--size',type=int,default=256)
    p.add_argument('--pilot-receipt',type=Path,help='Pin completed pilot for formal training')
    p.add_argument('--skip-pilot',action='store_true',help='Train with a recorded user waiver in an eligible benchmark cohort')
    a=p.parse_args()
    if a.amp_step and (not a.check or a.real_batch or a.backward):
        p.error('--amp-step requires --check and already includes real data and backward')
    if a.list:result={'protocol':PROTOCOL,'methods':sorted(METHODS),'baselines':sorted(BASELINES),'head':'fpn64','native_accuracy_reproduced':False,'swin_t_methods':sorted(swin_methods())}
    else:
        if a.config is None:p.error('--config required')
        cfg=yaml.safe_load(a.config.read_text(encoding='utf-8-sig'))
        if cfg.get('backbone') == 'swin_t':
            cfg['label_map'] = {int(k): v for k, v in cfg['label_map'].items()}
        if a.pilot_receipt:
            if not a.train or a.pilot or a.skip_pilot:
                p.error('--pilot-receipt requires formal --train')
            cfg['recipe_status'] = 'LOCKED'
            cfg['pilot_receipt'] = {
                'path': str(a.pilot_receipt.resolve(strict=True)),
                'sha256': runtime.file_sha(a.pilot_receipt),
            }
        validate_config(cfg)
        if (a.real_batch or a.backward) and not a.check:p.error('real-batch/backward require check')
        if (a.pilot or a.resume) and not a.train:p.error('pilot/resume require train')
        if a.skip_pilot and (not a.train or a.pilot):p.error('skip-pilot requires train and cannot combine with pilot')
        device=torch.device(a.device)
        if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
        if a.amp_step:result=runtime.check_amp_step(cfg,device)
        elif a.check:result=runtime.check(cfg,device,a.real_batch,a.backward)
        elif a.flops:
            if a.checkpoint is not None or a.receipt is not None:
                p.error('--flops measures architecture only; use --profile with checkpoint and receipt for verified trained measurements')
            if a.size!=256:p.error('--flops protocol requires size256')
            from rsbench_innovation.flops import measure
            result=measure(cfg,device)
        elif a.train:
            if a.run_dir is None:p.error('--train requires --run-dir')
            result=runtime.train(cfg,device,a.run_dir,a.pilot,a.resume,skip_pilot=a.skip_pilot)
        else:
            if a.checkpoint is None or a.receipt is None:p.error('profile requires checkpoint and receipt')
            result=runtime.profile(cfg,device,a.checkpoint,a.receipt,a.size)
    if a.output:runtime.write_json(a.output,result)
    print(json.dumps(runtime.canonical(result),indent=2,ensure_ascii=False))
    return 2 if result.get('unsupported_count',0) else 0

if __name__=='__main__':raise SystemExit(main())
