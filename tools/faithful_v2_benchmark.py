#!/usr/bin/env python3
"""Paper-specific complete fusion transfers on standard dual ResNet18 with complete native supervision.

Check validates structure and gradients, never published accuracy reproduction.
Training is explicit and retains existing audited split/checkpoint runtime.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,yaml
from rsbench_faithful_v2 import runtime
from rsbench_faithful_v2.model import METHODS,PROTOCOL,validate_config

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ('list','check','train','profile'):g.add_argument('--'+flag,action='store_true')
    p.add_argument('--config',type=Path);p.add_argument('--device',default='cpu')
    for flag in ('real-batch','backward','pilot'):p.add_argument('--'+flag,action='store_true')
    for flag in ('run-dir','resume','checkpoint','receipt','output'):p.add_argument('--'+flag,type=Path)
    p.add_argument('--size',type=int,default=256)
    a=p.parse_args()
    if a.list:result={'protocol':PROTOCOL,'methods':sorted(METHODS),'head':'paper_specific','native_accuracy_reproduced':False}
    else:
        if a.config is None:p.error('--config required')
        cfg=yaml.safe_load(a.config.read_text(encoding='utf-8-sig'))
        validate_config(cfg)
        if (a.real_batch or a.backward) and not a.check:p.error('real-batch/backward require check')
        if (a.pilot or a.resume) and not a.train:p.error('pilot/resume require train')
        device=torch.device(a.device)
        if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
        if a.check:result=runtime.check(cfg,device,a.real_batch,a.backward)
        elif a.train:
            if a.run_dir is None:p.error('--train requires --run-dir')
            result=runtime.train(cfg,device,a.run_dir,a.pilot,a.resume)
        else:
            if a.checkpoint is None or a.receipt is None:p.error('profile requires checkpoint and receipt')
            result=runtime.profile(cfg,device,a.checkpoint,a.receipt,a.size)
    if a.output:runtime.write_json(a.output,result)
    print(json.dumps(runtime.canonical(result),indent=2,ensure_ascii=False))
    return 0

if __name__=='__main__':raise SystemExit(main())
