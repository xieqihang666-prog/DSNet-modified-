"""
UNetFormer_LWGANet_L2 训练脚本 - Hanfeng 焊缝数据集
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

from models.LWGANet.UNetFormer_lwganet import UNetFormer_LWGANet_L2
from models.LWGANet.lwganet_losses import UnetFormerBinaryLoss
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


def seed_everything(seed=42):
    """设置所有随机种子确保可复现性"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    def worker_init_fn(worker_id):
        np.random.seed(seed + worker_id)

    return worker_init_fn


class Config:
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    # ===== 模型参数 =====
    num_classes = 1
    input_channels = 3
    decode_channels = 64
    dropout = 0.1
    window_size = 8

    # ===== 训练超参数（贝叶斯调优最佳参数） =====
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    img_size = 224
    min_lr = 2.2844556850020493e-08

    # ===== 损失函数权重 =====
    loss_bce_weight = 1.0
    loss_dice_weight = 1.0
    loss_aux_weight = 0.4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/lwganet_l2"
    log_dir = "./logs/lwganet_l2"


def get_transforms(mode='train', img_size=224):
    if mode == 'train':
        return Compose([
            Resize(img_size, img_size),
            HorizontalFlip(p=0.3420328146868397),
            VerticalFlip(p=0.012709563372047594),
            Rotate(limit=20, p=0.2542853455823514),
            RandomBrightnessContrast(
                brightness_limit=0.2815132947852186,
                contrast_limit=0.14985844582977498,
                p=0.20519146151781487
            ),
            GaussNoise(var_limit=(10, 20), p=0.06448851490160178),
            Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
            ToTensorV2()
        ])
    else:
        return Compose([
            Resize(img_size, img_size),
            Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
            ToTensorV2()
        ])


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg):
    model.train()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)  # (B,H,W,1) -> (B,1,H,W)

        outputs = model(images)  # 训练模式返回 (main, aux) 元组
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 提取主输出计算指标
        pred_for_metric = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        iou, dice, f1 = cal_metric(pred_for_metric, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}', 'IoU': f'{iou:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious), 'dice': np.mean(dices), 'f1': np.mean(f1s)}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)  # eval 模式返回单个 tensor
        loss = criterion(outputs, masks)

        pred_for_metric = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        iou, dice, f1 = cal_metric(pred_for_metric, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious), 'dice': np.mean(dices), 'f1': np.mean(f1s)}


def save_checkpoint(model, optimizer, epoch, best_dice, save_path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
    }, save_path)


def main():
    cfg = Config()
    worker_init_fn = seed_everything(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print("UNetFormer_LWGANet_L2 训练 - Hanfeng 焊缝数据集")
    print("=" * 80)
    print(f"图像尺寸: {cfg.img_size}x{cfg.img_size}")
    print(f"Batch Size: {cfg.batch_size}")
    print(f"学习率: {cfg.learning_rate}")
    print(f"训练轮数: {cfg.num_epochs}")
    print(f"损失: BCE({cfg.loss_bce_weight}) + Dice({cfg.loss_dice_weight}) + Aux({cfg.loss_aux_weight})")
    print("=" * 80)

    # 数据集
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset   = HanfengDataset(cfg.data_root, cfg.val_mode,   get_transforms('val',   cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)} 样本 | 验证集: {len(val_dataset)} 样本")

    # 模型
    model = UNetFormer_LWGANet_L2(
        num_classes=cfg.num_classes,
        decode_channels=cfg.decode_channels,
        dropout=cfg.dropout,
        window_size=cfg.window_size
    ).to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    # 损失函数
    criterion = UnetFormerBinaryLoss(
        bce_weight=cfg.loss_bce_weight,
        dice_weight=cfg.loss_dice_weight,
        aux_weight=cfg.loss_aux_weight
    ).to(cfg.device)

    # 优化器
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0

    print("\n" + "=" * 80)
    print("开始训练...")
    print("=" * 80)

    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics   = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n[Epoch {epoch+1}/{cfg.num_epochs}] LR: {current_lr:.2e}")
        print(f"[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f} | IoU: {train_metrics['iou']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'best.pth'))
            print(f"★ 保存最佳模型, Dice: {best_dice:.4f}")

        save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'latest.pth'))
        print("-" * 80)

    print(f"\n{'='*80}")
    print(f"训练完成! 最佳 Dice: {best_dice:.4f}")
    print(f"模型保存在: {cfg.save_dir}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
