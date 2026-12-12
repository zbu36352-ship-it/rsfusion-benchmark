"""Benchmark parameter count, latency, throughput and CUDA memory.

The H800 paper protocol uses BF16 autocast, inference batch size 1 and
training batch size 8.  Training throughput and peak training memory cover a
complete optimization step (forward + paper loss + backward + optimizer
update) after optimizer-state warm-up.
"""

import argparse
from contextlib import nullcontext
import os
import time

import torch

from m2dino.losses import M2DINOSegmentationLoss
from m2dino.models import M2DINO


def count_params(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def try_flops(model, optical, aux):
    try:
        from fvcore.nn import FlopCountAnalysis

        return float(FlopCountAnalysis(model, (optical, aux)).total())
    except Exception as exc:
        print(f"GFLOPs=N/A ({type(exc).__name__}: {exc})")
        return None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_batch(batch_size, args, device):
    optical = torch.randn(batch_size, 3, args.height, args.width, device=device)
    aux = torch.rand(batch_size, args.aux_chans, args.height, args.width, device=device)
    return optical, aux


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = M2DINO(
        args.weights_path,
        num_classes=args.num_classes,
        aux_chans=args.aux_chans,
        variant=args.variant,
        peft_mode=args.peft_mode,
        lora_rank=args.lora_rank,
        adapter_dim=args.adapter_dim,
        tasc_mode=args.tasc_mode,
    )
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.to(device)

    total, trainable = count_params(model)
    print(f"TotalParams={total} ({total / 1e6:.3f} M)")
    print(f"TrainableParams={trainable} ({trainable / 1e6:.3f} M)")
    print(f"TrainableRatio={100.0 * trainable / max(total, 1):.4f}%")
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"CheckpointSizeMiB={os.path.getsize(args.checkpoint) / 1024**2:.3f}")

    for name in ("backbone", "aux_expert", "fusion_23", "head"):
        module = getattr(model, name, None)
        if module is not None:
            sub_total, sub_trainable = count_params(module)
            print(f"Module[{name}] total={sub_total} trainable={sub_trainable}")

    if args.params_only:
        return

    infer_bs = args.inference_batch_size or args.batch_size
    train_bs = args.training_batch_size or args.batch_size
    optical, aux = make_batch(infer_bs, args, device)
    print(f"Precision={args.precision}")
    print(f"InferenceBatchSize={infer_bs}")
    print(f"TrainingBatchSize={train_bs}")

    model.eval()
    with torch.no_grad():
        for _ in range(args.warmup):
            with autocast_context(device, args.precision):
                model(optical, aux)
    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.iters):
            with autocast_context(device, args.precision):
                model(optical, aux)
    synchronize(device)
    elapsed = time.perf_counter() - start
    images = args.iters * infer_bs
    print(f"LatencyMsPerBatch={elapsed * 1000 / args.iters:.3f}")
    print(f"LatencyMsPerImage={elapsed * 1000 / images:.3f}")
    print(f"ThroughputFPS={images / elapsed:.3f}")
    if device.type == "cuda":
        print(f"InferencePeakMemoryMiB={torch.cuda.max_memory_allocated(device) / 1024**2:.3f}")

    flops = try_flops(model, optical[:1], aux[:1]) if args.flops else None
    if flops is not None:
        print(f"GFLOPs={flops / 1e9:.3f}")

    if args.train_memory or args.train_throughput:
        model.train()
        train_optical, train_aux = make_batch(train_bs, args, device)
        target = torch.randint(0, args.num_classes, (train_bs, args.height, args.width), device=device)
        criterion = M2DINOSegmentationLoss(
            ignore_index=255,
            dice_weight=args.dice_weight,
            boundary_weight=args.boundary_weight,
        )
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.train_lr,
            weight_decay=args.weight_decay,
        )

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                output = model(train_optical, train_aux)
                loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

        # Warm-up is essential here because AdamW optimizer states are lazily
        # initialized on the first optimizer step.
        for _ in range(args.train_warmup):
            train_step()
        synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(args.train_iters):
            train_step()
        synchronize(device)
        train_elapsed = time.perf_counter() - start
        train_images = args.train_iters * train_bs
        if args.train_throughput:
            print(f"TrainingThroughputImagesPerSec={train_images / train_elapsed:.3f}")
        if args.train_memory and device.type == "cuda":
            print(f"TrainingPeakMemoryMiB={torch.cuda.max_memory_allocated(device) / 1024**2:.3f}")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_path", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num_classes", type=int, default=8)
    parser.add_argument("--aux_chans", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Legacy common batch-size option. Prefer the explicit inference/training options below.",
    )
    parser.add_argument("--inference_batch_size", type=int, default=1)
    parser.add_argument("--training_batch_size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--train_warmup", type=int, default=10)
    parser.add_argument("--train_iters", type=int, default=50)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--variant", default="full", choices=sorted(M2DINO.VALID_VARIANTS))
    parser.add_argument("--peft_mode", default="m2dino", choices=sorted(M2DINO.VALID_PEFT))
    parser.add_argument("--lora_rank", type=int, default=2)
    parser.add_argument("--adapter_dim", type=int, default=128)
    parser.add_argument("--tasc_mode", default=None, choices=sorted(M2DINO.VALID_TASC))
    parser.add_argument("--flops", action="store_true")
    parser.add_argument("--train_memory", action="store_true")
    parser.add_argument("--train_throughput", action="store_true")
    parser.add_argument("--train_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=0.1)
    parser.add_argument("--dice_weight", type=float, default=1.0)
    parser.add_argument("--boundary_weight", type=float, default=0.5)
    parser.add_argument(
        "--params_only",
        action="store_true",
        help="Only build the model and report parameter counts; skip all forward passes.",
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
