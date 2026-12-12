import os
import argparse
import sys
import math
import json
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# Local imports
from m2dino.datasets import build_dataset, infer_aux_channels
from m2dino.models import M2DINO
from m2dino.evaluation.metrics import MetricLogger, calculate_semantic_segmentation
from m2dino.losses import M2DINOSegmentationLoss
from m2dino.utils import collate_fn_skip_corrupted, set_global_seed, setup_logger


def main(args):
    set_global_seed(args.seed)
    # --- 2. 初始化环境 ---
    torch.backends.cudnn.benchmark = False

    log_dir = os.path.join(args.save_dir, "logs")
    weight_dir = os.path.join(args.save_dir, "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)

    logger = setup_logger(log_dir)
    logger.info("===============================================")
    logger.info("🚀 DINOv3 + UperHead Training (BF16 Mode)")
    logger.info("===============================================")

    # --- CRITICAL CHECKS ---
    if not os.path.exists(args.dataset_config):
        logger.error(f"❌ Dataset config file not found at: {args.dataset_config}")
        sys.exit(1)

    # Only check for weights if not resuming
    if not args.resume and not os.path.exists(args.weights_path):
        logger.error(f"❌ Backbone weights file not found at: {args.weights_path}")
        sys.exit(1)

    # --- Load Dataset Config ---
    dataset_config = {}
    logger.info(f"📂 Loading dataset config from: {args.dataset_config}")
    with open(args.dataset_config, 'r', encoding='utf-8') as f:
        dataset_config = json.load(f)

    if 'num_classes' in dataset_config:
        args.num_classes = dataset_config['num_classes']
        logger.info(f"   -> Overriding num_classes to {args.num_classes}")

    user_class_names = dataset_config.get('class_names', [])
    eval_ignore_classes = dataset_config.get('eval_ignore_classes', [])
    if len(user_class_names) != args.num_classes:
        logger.warning(
            f"⚠️ Class names count ({len(user_class_names)}) does not match num_classes ({args.num_classes})")
        if len(user_class_names) < args.num_classes:
            user_class_names.extend([f"Class_{i}" for i in range(len(user_class_names), args.num_classes)])

    for k, v in vars(args).items():
        logger.info(f"Config - {k}: {v}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 3. 数据集加载 ---
    try:
        train_dataset = build_dataset(
            dataset_type=args.dataset_type,
            data_path=args.data_path,
            mode="train",
            img_size=args.img_size,
            config_path=args.dataset_config,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn_skip_corrupted
        )

        val_dataset = build_dataset(
            dataset_type=args.dataset_type,
            data_path=args.data_path,
            mode="val",
            img_size=args.img_size,
            config_path=args.dataset_config,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_fn_skip_corrupted
        )

        aux_chans = infer_aux_channels(train_dataset)
        logger.info(f"✅ Data Loaded: Train[{len(train_dataset)}] | Val[{len(val_dataset)}]")
        logger.info(f"ℹ️ Aux Channels: {aux_chans}")

    except Exception as e:
        logger.error(f"❌ Dataset Init Failed: {e}")
        return

    # --- 4. 模型初始化 ---
    logger.info(f"🏗️ Building Model with Backbone: {args.weights_path if not args.resume else 'from checkpoint'}")

    model = M2DINO(
        backbone_weights_path=args.weights_path if not args.resume else "",  # Don't load if resuming
        num_classes=args.num_classes,
        in_chans=3,
        aux_chans=aux_chans,
        variant=args.variant,
        peft_mode=args.peft_mode,
        lora_rank=args.lora_rank,
        adapter_dim=args.adapter_dim,
        tasc_mode=args.tasc_mode,
    ).to(device)

    # --- 5. 优化器 ---
    # ================= 1. 定义超参数 =================
    base_lr = args.lr  # 冻结的主干及 Adapter 的基础学习率
    high_lr = base_lr * 10
    weight_decay = args.weight_decay
    total_epochs = args.num_epochs  # 您的总训练 Epoch 数
    warmup_epochs = 5  # 预热 Epoch 数

    # ================= 2. 参数分组 =================
    base_params = []
    high_lr_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if args.peft_mode == "m2dino":
            # Paper protocol: only the selected *pretrained* backbone
            # normalization / positional parameters use 1e-5. Inserted H-M3E
            # adapters and all trainable auxiliary/fusion/decoder modules use
            # the 10x adaptation LR (1e-4 with the default base LR).
            is_selected_pretrained = name.startswith("backbone.") and (
                "norm" in name or "rope_embed" in name or "pos_embed" in name
            ) and not (
                "hm3e_adapters" in name or "aux_projector" in name
            )
            if is_selected_pretrained:
                base_params.append(param)
            else:
                high_lr_params.append(param)
        else:
            # Reviewer PEFT controls use one common 1e-5 LR for every trainable
            # parameter in the corresponding FullFT/LoRA/Adapter setup.
            base_params.append(param)

    optimizer_grouped_parameters = []
    if base_params:
        optimizer_grouped_parameters.append(
            {"params": base_params, "lr": base_lr, "weight_decay": weight_decay}
        )
    if high_lr_params:
        optimizer_grouped_parameters.append(
            {"params": high_lr_params, "lr": high_lr, "weight_decay": weight_decay}
        )

    # ================= 3. 实例化优化器与调度器 =================
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)

    # 前 5 个 Epoch 线性预热 (1% -> 100%)
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs
    )

    # 剩余 Epoch 余弦退火至接近 0
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=(total_epochs - warmup_epochs),
        eta_min=1e-6
    )

    # 组合调度器
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"🔥 Trainable Params: {trainable_count / 1e6:.2f} M")
    logger.info(
        "Optimizer groups: base_lr=%g (%d tensors), adaptation_lr=%g (%d tensors)",
        base_lr,
        len(base_params),
        high_lr,
        len(high_lr_params),
    )
    logger.info("Using SequentialLR scheduler with Warmup + Cosine Decay.")

    # --- 7. 损失函数 ---
    if args.loss_mode == "paper":
        criterion = M2DINOSegmentationLoss(
            ignore_index=255,
            dice_weight=args.dice_weight,
            boundary_weight=args.boundary_weight,
        )
        logger.info(
            "Using paper loss: CE + %.3f*Dice + %.3f*Boundary (fixed Sobel).",
            args.dice_weight,
            args.boundary_weight,
        )
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=255)
        logger.info("Using diagnostic CE-only loss (ignore_index=255).")

    # --- 8. 恢复训练 ---
    metric_logger = MetricLogger(num_classes=args.num_classes, ignore_classes=eval_ignore_classes)
    val_metric_logger = MetricLogger(num_classes=args.num_classes, ignore_classes=eval_ignore_classes)
    start_epoch = 0
    best_miou = 0.0
    epochs_without_improvement = 0

    if args.resume and os.path.exists(args.resume):
        logger.info(f"🔄 Resuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])
        if args.resume_training_state:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info("✅ Optimizer and scheduler states restored for exact training continuation.")
        else:
            logger.info("ℹ️ Optimizer and scheduler states were reset (resume_training_state=False).")
        start_epoch = checkpoint['epoch'] + 1
        best_miou = checkpoint.get('best_miou', 0.0)

        logger.info(f"✅ Resume Successful. Starting from Epoch {start_epoch + 1}.")
    else:
        logger.info("✨ Starting Training from Scratch.")

    # ====================================================
    # Training Loop
    # ====================================================
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    logger.info(f"🚀 Using Mixed Precision: {dtype}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        metric_logger.reset()
        total_loss = 0
        current_lr = optimizer.param_groups[0]['lr']

        pbar = tqdm(train_loader, desc=f"Ep {epoch + 1}/{args.num_epochs} [Train] LR={current_lr:.1e}")

        for i, (optical, aux, masks) in enumerate(pbar):
            if optical is None:
                logger.warning(f"Skipping a batch because all samples in it were corrupted.")
                continue

            optical = optical.to(device)
            aux = aux.to(device)
            masks = masks.to(device)

            if torch.isnan(optical).any() or torch.isinf(optical).any() or torch.isnan(aux).any() or torch.isinf(
                    aux).any():
                logger.warning(f"⚠️ NaN found in input! Skipping batch {i}")
                continue

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(dtype=dtype):
                outputs = model(optical, aux)
                loss = criterion(outputs, masks.long())

            if not math.isfinite(loss.item()):
                logger.warning(f"⚠️ Loss is {loss.item()} (NaN or Inf) at batch {i}. Skipping backward pass.")
                # Clear gradients just in case
                optimizer.zero_grad()
                continue

            loss.backward()

            # Gradient Clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)

            # Check for exploding gradients
            if not math.isfinite(grad_norm):
                logger.warning(f"⚠️ Gradient norm is {grad_norm} (NaN or Inf) at batch {i}. Skipping step.")
                optimizer.zero_grad()
                continue

            optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                pred_label = calculate_semantic_segmentation(outputs, target_size=masks.shape[-2:])
                metric_logger.update(pred_label, masks)

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Grad": f"{grad_norm:.2f}"})

        scheduler.step()

        train_loss_avg = total_loss / len(train_loader) if len(train_loader) > 0 else 0
        train_metrics = metric_logger.compute()

        # ====================================================
        # Validation Loop
        # ====================================================
        model.eval()
        val_metric_logger.reset()
        val_total_loss = 0

        logger.info(f"🔍 Validating Epoch {epoch + 1}...")

        with torch.no_grad():
            for optical, aux, masks in tqdm(val_loader, desc="[Val]"):
                if optical is None:
                    continue

                optical = optical.to(device)
                aux = aux.to(device)
                masks = masks.to(device)

                with torch.cuda.amp.autocast(dtype=dtype):
                    outputs = model(optical, aux)
                    loss = criterion(outputs, masks.long())

                val_total_loss += loss.item()
                pred_label = calculate_semantic_segmentation(outputs, target_size=masks.shape[-2:])
                val_metric_logger.update(pred_label, masks)

        val_loss_avg = val_total_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_metrics = val_metric_logger.compute()

        logger.info(
            f"\n📊 Epoch [{epoch + 1}/{args.num_epochs}] Summary:\n"
            f"   Train Loss: {train_loss_avg:.4f} | mIoU: {train_metrics['mIoU']:.4f}\n"
            f"   Val   Loss: {val_loss_avg:.4f}   | mIoU: {val_metrics['mIoU']:.4f} | OA: {val_metrics['OA']:.4f}"
        )

        logger.info("   Val Per-Class IoU:")
        for idx, iou in enumerate(val_metrics['IoU']):
            name = user_class_names[idx] if idx < len(user_class_names) else str(idx)
            mark = "⭐" if iou > 0.5 else "  "
            logger.info(f"   {mark} {name:<10}: {iou:.4f}")

        # --- Checkpoint Saving / Early Stopping ---
        improved = val_metrics['mIoU'] > (best_miou + args.early_stop_min_delta)
        if improved:
            best_miou = val_metrics['mIoU']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_miou': best_miou,
        }

        # Keep only two checkpoints for reviewer runs: the latest recovery
        # point and the best validation checkpoint. This avoids accumulating
        # multi-GB periodic snapshots while still supporting interruption
        # recovery and final model selection.
        torch.save(checkpoint_data, os.path.join(weight_dir, "last_checkpoint.pth"))

        if improved:
            save_path = os.path.join(weight_dir, "best_checkpoint_bf32_resume2.pth")
            torch.save(checkpoint_data, save_path)
            logger.info(f"🏆 New Best Record! Saved to {save_path}")

        if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
            logger.info(
                f"🛑 Early stopping: validation mIoU did not improve by more than "
                f"{args.early_stop_min_delta:.6f} for {args.early_stop_patience} consecutive epochs."
            )
            break

    logger.info("Training Finished.")


def build_parser():
    parser = argparse.ArgumentParser(description="Train DINOv3 + UperHead")

    # Paths
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--dataset_type", choices=["multimodal", "dw9c"], default="multimodal")
    parser.add_argument("--weights_path", type=str, default="dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    parser.add_argument("--save_dir", type=str, default="./outputs/m2dino/default")
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--resume_training_state",
        action="store_true",
        help="Restore optimizer and scheduler states from --resume for exact continuation.",
    )

    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument(
        "--loss_mode",
        choices=["paper", "ce"],
        default="paper",
        help="'paper' uses CE+Dice+Boundary; 'ce' is retained only for diagnostic/legacy controls.",
    )
    parser.add_argument("--dice_weight", type=float, default=1.0)
    parser.add_argument("--boundary_weight", type=float, default=0.5)

    # Model & Data Config
    parser.add_argument("--num_classes", type=int, default=19)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop when validation mIoU has not improved for this many epochs; <=0 disables early stopping.",
    )
    parser.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=1e-4,
        help="Minimum validation mIoU increase required to reset early-stopping patience.",
    )

    # Reviewer experiments
    parser.add_argument(
        "--variant",
        choices=["full", "rgb_only", "aux_only", "simple_fusion", "hm3e", "hm3e_glm"],
        default="full",
        help="Architecture ablation. 'full' is the released M2-DINO path.",
    )
    parser.add_argument(
        "--peft_mode",
        choices=["m2dino", "full_ft", "lora", "adapter"],
        default="m2dino",
        help="Backbone adaptation strategy. Use variant=simple_fusion for neutral LoRA/Adapter baselines.",
    )
    parser.add_argument("--lora_rank", type=int, default=2)
    parser.add_argument("--adapter_dim", type=int, default=128)
    parser.add_argument(
        "--tasc_mode",
        choices=["tasc", "none", "ungated_aux", "optical"],
        default=None,
        help="Controlled shallow-skip ablation; defaults to tasc only for variant=full.",
    )

    return parser


if __name__ == "__main__":
    parser = build_parser()

    args = parser.parse_args()
    main(args)
