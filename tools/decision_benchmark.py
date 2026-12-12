"""Train/measure EFN and DF-FCN adapters without modifying existing tracks."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--efficiency', action='store_true')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='Synthetic only, no pretrained downloads, no ranking results')
    parser.add_argument('--smoke-epochs', type=int, default=1)
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--amp', action='store_true', help='Efficiency only; training precision comes from config')
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.smoke_epochs < 1:
        parser.error('Thread and smoke epoch counts must be positive')
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.chdir(ROOT)
    import torch
    import yaml
    from rsbench_decision.engine import train, measure
    torch.set_num_threads(args.cpu_threads)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.smoke:
        if not args.train:
            parser.error('--smoke is a training pipeline check')
        cfg.update(dataset='SYNTHETIC_ONLY', pretrained=False, epochs=args.smoke_epochs,
                   batch_size=2, train_crop=32, synthetic_samples=4,
                   workers=0, persistent_workers=False, amp=False)
    if args.efficiency and not args.checkpoint:
        parser.error('Efficiency requires a trained --checkpoint')
    stop = {'stop': False}
    def request_stop(signum, frame):
        stop['stop'] = True
        print('Stop requested; save last.pt after current epoch and validation.', flush=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with contextlib.ExitStack() as stack:
        if args.device == 'cuda':
            import fcntl
            path = ROOT / 'runs/.mechanism_selected10_gpu.lock'
            path.parent.mkdir(exist_ok=True)
            lock = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('GPU is reserved by an existing benchmark queue; run after it completes')
        if args.train:
            train(cfg, args.output, device=args.device, synthetic=args.smoke,
                  validation_only=args.validation_only, resume=args.resume,
                  stop_after_epoch=args.stop_after_epoch, stop_request=stop)
        else:
            measure(cfg, args.checkpoint, args.output, device=args.device, size=args.size,
                    batch=args.batch, warmup=args.warmup, repeats=args.repeats, amp=args.amp)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
