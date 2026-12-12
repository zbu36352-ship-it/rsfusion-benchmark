import argparse
import json
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from m2dino.datasets import build_dataset, infer_aux_channels
from m2dino.evaluation.metrics import MetricLogger, calculate_semantic_segmentation
from m2dino.models import M2DINO
from m2dino.utils import collate_fn_skip_corrupted, set_global_seed


def perturb_aux(aux, mode, noise_std=0.1, shift_x=0, shift_y=0):
    if mode == "clean":
        return aux
    if mode == "missing":
        return torch.zeros_like(aux)
    if mode == "noise":
        return torch.clamp(aux + torch.randn_like(aux) * noise_std, 0.0, 1.0)
    if mode == "shift":
        shifted = torch.roll(aux, shifts=(shift_y, shift_x), dims=(-2, -1))
        if shift_y > 0:
            shifted[..., :shift_y, :] = 0
        elif shift_y < 0:
            shifted[..., shift_y:, :] = 0
        if shift_x > 0:
            shifted[..., :, :shift_x] = 0
        elif shift_x < 0:
            shifted[..., :, shift_x:] = 0
        return shifted
    raise ValueError(f"Unsupported aux perturbation: {mode}")


def evaluate(args):
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.dataset_config, "r", encoding="utf-8") as file:
        dataset_config = json.load(file)

    num_classes = dataset_config.get("num_classes", args.num_classes)
    class_names = dataset_config.get("class_names", [])
    eval_ignore_classes = dataset_config.get("eval_ignore_classes", [])

    dataset = build_dataset(
        dataset_type=args.dataset_type,
        data_path=args.data_path,
        mode=args.split,
        img_size=args.img_size,
        config_path=args.dataset_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn_skip_corrupted,
    )

    model = M2DINO(
        backbone_weights_path="",
        num_classes=num_classes,
        in_chans=3,
        aux_chans=infer_aux_channels(dataset),
        variant=args.variant,
        peft_mode=args.peft_mode,
        lora_rank=args.lora_rank,
        adapter_dim=args.adapter_dim,
        tasc_mode=args.tasc_mode,
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    metrics = MetricLogger(num_classes=num_classes, ignore_classes=eval_ignore_classes)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if args.save_pred_dir:
        os.makedirs(args.save_pred_dir, exist_ok=True)
    if args.save_gt_dir:
        os.makedirs(args.save_gt_dir, exist_ok=True)

    sample_offset = 0

    with torch.no_grad():
        for optical, aux, masks in tqdm(loader, desc=f"[{args.split}]"):
            if optical is None:
                continue
            optical = optical.to(device)
            aux = aux.to(device)
            masks = masks.to(device)
            aux = perturb_aux(
                aux,
                args.aux_perturbation,
                noise_std=args.aux_noise_std,
                shift_x=args.aux_shift_x,
                shift_y=args.aux_shift_y,
            )

            with torch.cuda.amp.autocast(dtype=dtype):
                outputs = model(optical, aux)
            predictions = calculate_semantic_segmentation(outputs, target_size=masks.shape[-2:])
            metrics.update(predictions, masks)

            if args.save_pred_dir or args.save_gt_dir:
                batch_size = predictions.shape[0]
                for local_index in range(batch_size):
                    dataset_index = sample_offset + local_index
                    if dataset_index < len(dataset.image_files):
                        name = os.path.basename(dataset.image_files[dataset_index])
                    else:
                        name = f"sample_{dataset_index:06d}.png"
                    stem, _ = os.path.splitext(name)
                    png_name = stem + ".png"
                    if args.save_pred_dir:
                        pred = predictions[local_index].detach().cpu().to(torch.uint8).numpy()
                        Image.fromarray(pred, mode="L").save(os.path.join(args.save_pred_dir, png_name))
                    if args.save_gt_dir:
                        gt = masks[local_index].detach().cpu().to(torch.uint8).numpy()
                        Image.fromarray(gt, mode="L").save(os.path.join(args.save_gt_dir, png_name))
                sample_offset += batch_size

    result = metrics.compute()
    print(f"mIoU: {result['mIoU']:.4f}")
    print(f"OA:    {result['OA']:.4f}")
    for index, iou in enumerate(result["IoU"]):
        name = class_names[index] if index < len(class_names) else f"Class_{index}"
        print(f"{name:<20} IoU={iou:.4f}")
    return result


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate an M2-DINO checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--dataset_config", required=True)
    parser.add_argument("--dataset_type", choices=["dw9c", "multimodal"], default="multimodal")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--num_classes", type=int, default=19)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variant",
        choices=["full", "rgb_only", "aux_only", "simple_fusion", "hm3e", "hm3e_glm"],
        default="full",
    )
    parser.add_argument("--peft_mode", choices=["m2dino", "full_ft", "lora", "adapter"], default="m2dino")
    parser.add_argument("--lora_rank", type=int, default=2)
    parser.add_argument("--adapter_dim", type=int, default=128)
    parser.add_argument("--tasc_mode", choices=["tasc", "none", "ungated_aux", "optical"], default=None)
    parser.add_argument(
        "--aux_perturbation",
        choices=["clean", "missing", "noise", "shift"],
        default="clean",
    )
    parser.add_argument("--aux_noise_std", type=float, default=0.1)
    parser.add_argument("--aux_shift_x", type=int, default=0)
    parser.add_argument("--aux_shift_y", type=int, default=0)
    parser.add_argument("--save_pred_dir", default=None)
    parser.add_argument("--save_gt_dir", default=None)
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
