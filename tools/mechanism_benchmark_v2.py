#!/usr/bin/env python3
"""Shared-backbone mechanism benchmark. All long training is explicit --train."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--list',action='store_true')
    group.add_argument('--check',action='store_true')
    group.add_argument('--train',action='store_true')
    group.add_argument('--profile',action='store_true')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--real-batch',action='store_true')
    parser.add_argument('--backward',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--size',type=int,default=256)
    parser.add_argument('--precision',choices=('fp32','amp'),default=None,help='Profile-only inference precision (default: fp32); training configuration remains unchanged')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.precision is not None and not args.profile: parser.error('--precision is a profile-only modifier')
    from rsbench_mechanism_v2 import runtime
    if args.list:
        from rsbench_mechanism_v2.catalog import CATALOG
        result={'scope':'shared_backbone_mechanism_transfers_not_native_models','methods':[asdict(e) for e in CATALOG.values()]}
    else:
        if args.config is None: parser.error('--config is required')
        if (args.real_batch or args.backward) and not args.check: parser.error('--real-batch/--backward are check modifiers')
        if (args.pilot or args.resume) and not args.train: parser.error('--pilot/--resume are train modifiers')
        cfg=yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
        if not isinstance(cfg,dict): parser.error('Config must be a mapping')
        device=torch.device(args.device)
        if device.type=='cuda' and not torch.cuda.is_available(): parser.error('CUDA requested but unavailable')
        try:
            if args.check: result=runtime.check(cfg,device,args.real_batch,args.backward)
            elif args.train:
                if args.run_dir is None: parser.error('--train requires a new --run-dir, or original directory for --resume')
                result=runtime.train(cfg,device,args.run_dir,args.pilot,args.resume)
            else:
                if args.checkpoint is None or args.receipt is None: parser.error('--profile requires trained --checkpoint and --receipt')
                result=runtime.profile(cfg,device,args.checkpoint,args.receipt,args.size,args.precision or 'fp32')
        except Exception as exc:
            result={'status':'BLOCKED','exception':type(exc).__name__,'message':str(exc),
                    'scope':'No fallback or synthetic benchmark ranking produced'}
            if args.output: runtime.write_json(args.output,result)
            print(json.dumps(result,indent=2,ensure_ascii=False));return 2
    if args.output: runtime.write_json(args.output,result)
    print(json.dumps(runtime.canonical(result),indent=2,ensure_ascii=False))
    return 0


if __name__=='__main__': raise SystemExit(main())
