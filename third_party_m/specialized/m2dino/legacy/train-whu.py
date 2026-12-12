import os
import argparse
import sys
import logging
import datetime
import math
import numpy as np
import json
import random
from tqdm import tqdm

# --- 1. Path setup to import local modules ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# Local imports
from dataset.multimodal import MultiModalDataset
from wrappers.dino_mask2former import DinoMask2Former
from utils.metrics import MetricLogger, calculate_semantic_segmentation


# ======================================================================================
# Helper Functions
# ======================================================================================

def set_global_seed(seed=42):
    """Sets the global random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"✅ Global random seed set to: {seed}")


def setup_logger(log_dir):
    """Sets up the logger for training."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("DINOv3_Train")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    log_file = os.path.join(log_dir, f'train_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def collate_fn_skip_corrupted(batch):
    """Custom collate_fn that filters out None values from the batch."""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None
    return torch.utils.data.dataloader.default_collate(batch)


# ======================================================================================
# Main Training Function
# ======================================================================================

def main(args):
    # --- 1. Environment Setup ---
    log_dir = os.path.join(args.save_dir, "logs")
    weight_dir = os.path.join(args.save_dir, "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)

    logger = setup_logger(log_dir)
    set_global_seed(args.seed)

    logger.info("===============================================")
    logger.info("🚀 DINOv3 + UperHead Training (BF16 Mode)")
    logger.info("===============================================")

    # --- 2. Configuration Validation and Logging ---
    if not os.path.exists(args.dataset_config):
        logger.error(f"❌ Dataset config file not found at: {args.dataset_config}")
        sys.exit(1)
    if not args.resume and not os.path.exists(args.weights_path):
        logger.error(f"❌ Backbone weights file not found at: {args.weights_path}")
        sys.exit(1)

    with open(args.dataset_config, 'r', encoding='utf-8') as f:
        dataset_config = json.load(f)

    args.num_classes = dataset_config.get('num_classes', args.num_classes)
    user_class_names = dataset_config.get('class_names', [])
    if len(user_class_names) != args.num_classes:
        user_class_names.extend([f"Class_{i}" for i in range(len(user_class_names), args.num_classes)])

    logger.info("------------ Training Configuration ------------")
    for k, v in vars(args).items():
        logger.info(f"{k:<20}: {v}")
    logger.info("------------------------------------------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 3. Data Loading ---
    try:
        train_dataset = MultiModalDataset(data_path=args.data_path, mode='train', img_size=args.img_size, config_path=args.dataset_config)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate_fn_skip_corrupted)
        val_dataset = MultiModalDataset(data_path=args.data_path, mode='val', img_size=args.img_size, config_path=args.dataset_config)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn_skip_corrupted)
        aux_chans = len(train_dataset.aux_modes) if train_dataset.aux_modes else 1
        logger.info(f"✅ Data Loaded: Train[{len(train_dataset)}] | Val[{len(val_dataset)}] | Aux Channels: {aux_chans}")
    except Exception as e:
        logger.error(f"❌ Dataset Initialization Failed: {e}")
        return

    # --- 4. Model Initialization ---
    model = DinoMask2Former(
        backbone_weights_path=args.weights_path if not args.resume else "",
        num_classes=args.num_classes,
        in_chans=3,
        aux_chans=aux_chans
    ).to(device)

    # --- 5. Optimizer and Scheduler ---
    base_params, high_lr_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "csdf_fusion" in name or "gated_lat" in name or "dense_multiscale" in name or "channel_attn" in name:
            high_lr_params.append(param)
        else:
            base_params.append(param)

    optimizer_grouped_parameters = [
        {"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": high_lr_params, "lr": args.lr * args.high_lr_factor, "weight_decay": args.weight_decay},
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)

    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=args.warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=(args.num_epochs - args.warmup_epochs), eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[args.warmup_epochs])

    logger.info(f"🔥 Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M")
    logger.info("Using SequentialLR scheduler with Warmup + Cosine Decay.")

    # --- 6. Loss Function ---
    class_weights = torch.ones(args.num_classes, device=device)
    # Note: You can still manually adjust specific class weights here if needed
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
    logger.info("Using CrossEntropyLoss.")

    # --- 7. Resume Training ---
    start_epoch, best_miou = 0, 0.0
    if args.resume and os.path.exists(args.resume):
        logger.info(f"🔄 Resuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_miou = checkpoint.get('best_miou', 0.0)
        logger.info(f"✅ Resumed from epoch {start_epoch}. Best mIoU so far: {best_miou:.4f}")
    else:
        logger.info("✨ Starting Training from Scratch.")

    # --- 8. Training & Validation Loop ---
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    logger.info(f"🚀 Using Mixed Precision: {dtype}")

    for epoch in range(start_epoch, args.num_epochs):
        # --- Training ---
        model.train()
        metric_logger = MetricLogger(num_classes=args.num_classes)
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Ep {epoch + 1}/{args.num_epochs} [Train] LR={optimizer.param_groups[0]['lr']:.1e}")

        for i, (optical, aux, masks) in enumerate(pbar):
            if optical is None: continue
            optical, aux, masks = optical.to(device), aux.to(device), masks.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(dtype=dtype):
                outputs = model(optical, aux)
                loss = criterion(outputs, masks.long())

            if not math.isfinite(loss.item()):
                logger.warning(f"⚠️ Loss is {loss.item()} at batch {i}. Skipping backward pass.")
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)

            if not math.isfinite(grad_norm):
                logger.warning(f"⚠️ Grad norm is {grad_norm} at batch {i}. Skipping optimizer step.")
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

        # --- Validation ---
        model.eval()
        val_metric_logger = MetricLogger(num_classes=args.num_classes)
        val_total_loss = 0
        with torch.no_grad():
            for optical, aux, masks in tqdm(val_loader, desc="[Val]"):
                if optical is None: continue
                optical, aux, masks = optical.to(device), aux.to(device), masks.to(device)
                with torch.cuda.amp.autocast(dtype=dtype):
                    outputs = model(optical, aux)
                    loss = criterion(outputs, masks.long())
                val_total_loss += loss.item()
                pred_label = calculate_semantic_segmentation(outputs, target_size=masks.shape[-2:])
                val_metric_logger.update(pred_label, masks)

        val_loss_avg = val_total_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_metrics = val_metric_logger.compute()

        # --- Logging & Checkpointing ---
        logger.info(
            f"\n📊 Epoch [{epoch + 1}/{args.num_epochs}] Summary:\n"
            f"   Train Loss: {train_loss_avg:.4f} | mIoU: {train_metrics['mIoU']:.4f}\n"
            f"   Val   Loss: {val_loss_avg:.4f}   | mIoU: {val_metrics['mIoU']:.4f} | OA: {val_metrics['OA']:.4f}"
        )
        logger.info("   Val Per-Class IoU:")
        for idx, iou in enumerate(val_metrics['IoU']):
            logger.info(f"     {user_class_names[idx]:<10}: {iou:.4f}")

        checkpoint_data = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'best_miou': best_miou}
        if (epoch + 1) % args.checkpoint_interval == 0:
            torch.save(checkpoint_data, os.path.join(weight_dir, f"epoch_{epoch + 1}.pth"))

        if val_metrics['mIoU'] > best_miou:
            best_miou = val_metrics['mIoU']
            checkpoint_data['best_miou'] = best_miou
            save_path = os.path.join(weight_dir, args.best_checkpoint_name)
            torch.save(checkpoint_data, save_path)
            logger.info(f"🏆 New Best mIoU: {best_miou:.4f}! Saved to {save_path}")

    logger.info("✅ Training Finished.")


# ======================================================================================
# Configuration and Entry Point
# ======================================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DINOv3 + UperHead for Semantic Segmentation")

    # --- Paths and Directories ---
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    default_save_dir = f"./output/whu-opt-sar/exp_{date_str}"
    parser.add_argument("--data_path", type=str, default="/home/ubuntu/workspace/hyb/SaSAM-main/data/whu-opt-sar-processed", help="Root directory of the dataset.")
    parser.add_argument("--weights_path", type=str, default="/home/ubuntu/workspace/hyb/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth", help="Path to pretrained backbone weights.")
    parser.add_argument("--save_dir", type=str, default=default_save_dir, help="Directory to save logs and model weights.")
    parser.add_argument("--dataset_config", type=str, default="dataset/whu-opt-sar_config.json", help="Path to the dataset JSON config file.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume training from.")
    parser.add_argument("--best_checkpoint_name", type=str, default="best_model.pth", help="Filename for the best model checkpoint.")

    # --- Training Hyperparameters ---
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per GPU.")
    parser.add_argument("--num_epochs", type=int, default=150, help="Total number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Base learning rate for the optimizer.")
    parser.add_argument("--high_lr_factor", type=float, default=10.0, help="Multiplier for the learning rate of newly added layers.")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay for the optimizer.")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Number of warmup epochs for the learning rate scheduler.")
    parser.add_argument("--grad_clip_norm", type=float, default=0.1, help="Maximum norm for gradient clipping.")
    parser.add_argument("--checkpoint_interval", type=int, default=10, help="Save a checkpoint every N epochs.")

    # --- Model & Data Config ---
    parser.add_argument("--num_classes", type=int, default=8, help="Number of semantic classes (will be overridden by dataset_config).")
    parser.add_argument("--img_size", type=int, default=512, help="Input image size.")

    # --- System ---
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loading workers.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for reproducibility.")

    args = parser.parse_args()
    main(args)
