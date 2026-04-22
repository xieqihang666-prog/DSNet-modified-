"""
CS²-Net-Stripe 训练脚本
基于 UNeXt-Stripe 训练流程，替换为 CS²-Net 模型
使用 CS²-Net 原生损失函数 (MSE + Dice)
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

# CS²-Net 模型和损失函数
from models.CSNet.csnet import CSNet
from utils.csnet_losses import CS2NetLoss

# 沿用 UNeXt-Stripe 的数据集和指标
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

    # 确保结果可复现（会牺牲5-10%性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 用于DataLoader的多进程
    def worker_init_fn(worker_id):
        np.random.seed(seed + worker_id)

    return worker_init_fn


class Config:
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    # ===== 模型配置 =====
    num_classes = 1
    input_channels = 3

    # ===== 训练超参数（沿用 UNeXt-Stripe 的贝叶斯调优结果） =====
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    img_size = 224
    min_lr = 2.2844556850020493e-08

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/cs2net_stripe"
    log_dir = "./logs/cs2net_stripe"

    # ===== CS²-Net 损失函数权重 =====
    loss_mse_weight = 1.0
    loss_dice_weight = 1.0


def get_transforms(mode='train', img_size=512):
    """沿用 UNeXt-Stripe 的数据增强配置"""
    if mode == 'train':
        return Compose([
            Resize(img_size, img_size),

            # ===== 数据增强参数（贝叶斯调优最佳配置） =====
            HorizontalFlip(p=0.3420328146868397),
            VerticalFlip(p=0.012709563372047594),

            Rotate(limit=20, p=0.2542853455823514),

            RandomBrightnessContrast(
                brightness_limit=0.2815132947852186,
                contrast_limit=0.14985844582977498,
                p=0.20519146151781487
            ),

            GaussNoise(
                var_limit=(10, 20),
                p=0.06448851490160178
            ),

            Normalize(
                mean=[0.105, 0.105, 0.105],
                std=[0.203, 0.203, 0.203],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
    else:
        return Compose([
            Resize(img_size, img_size),
            Normalize(
                mean=[0.105, 0.105, 0.105],
                std=[0.203, 0.203, 0.203],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg):
    """训练一个 epoch"""
    model.train()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {
        'total': [],
        'mse': [],
        'dice': []
    }

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        # Forward pass
        outputs = model(images)

        # 计算损失（CS²-Net 返回 loss 和 loss_dict）
        loss, loss_dict = criterion(outputs, masks)

        # 记录各项损失
        for key in loss_dict:
            if key in loss_details:
                loss_details[key].append(loss_dict[key])

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        # 显示详细损失
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'Dice': f'{dice:.4f}',
            'MSE': f'{loss_dict.get("mse", 0):.4f}',
            'DiceLoss': f'{loss_dict.get("dice", 0):.4f}'
        })

    # 计算平均指标
    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    # 添加详细损失
    for key in loss_details:
        if loss_details[key]:
            metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    """验证模型"""
    model.eval()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {
        'total': [],
        'mse': [],
        'dice': []
    }

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        # 计算损失
        loss, loss_dict = criterion(outputs, masks)

        # 记录各项损失
        for key in loss_dict:
            if key in loss_details:
                loss_details[key].append(loss_dict[key])

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    # 计算平均
    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    # 添加详细损失
    for key in loss_details:
        if loss_details[key]:
            metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


def save_checkpoint(model, optimizer, epoch, best_dice, save_path):
    """保存模型检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
    }, save_path)


def train_cs2net():
    """CS²-Net 训练主函数"""
    cfg = Config()

    # 设置随机种子（必须在最开始！）
    worker_init_fn = seed_everything(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print("CS²-Net-Stripe 训练")
    print("=" * 80)
    print(f"损失函数: MSE + Dice Loss")
    print(f"  - MSE 权重: {cfg.loss_mse_weight}")
    print(f"  - Dice 权重: {cfg.loss_dice_weight}")
    print("=" * 80)

    # ===== 数据集 =====
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = HanfengDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=worker_init_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        worker_init_fn=worker_init_fn
    )

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # ===== 模型 =====
    model = CSNet(num_classes=cfg.num_classes, input_channels=cfg.input_channels).to(cfg.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # ===== 损失函数（CS²-Net 原生） =====
    criterion = CS2NetLoss(
        mse_weight=cfg.loss_mse_weight,
        dice_weight=cfg.loss_dice_weight
    ).to(cfg.device)
    print(f"\n使用 CS2NetLoss (MSE + Dice)")

    # ===== 优化器（沿用 UNeXt-Stripe 的配置） =====
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0

    # ===== 训练循环 =====
    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        # 打印结果
        print(f"\n[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f} | IoU: {train_metrics['iou']:.4f}")
        print(f"        MSE: {train_metrics.get('loss_mse', 0):.4f} | DiceLoss: {train_metrics.get('loss_dice', 0):.4f}")

        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")
        print(f"        MSE: {val_metrics.get('loss_mse', 0):.4f} | DiceLoss: {val_metrics.get('loss_dice', 0):.4f}")

        # 保存最佳模型
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'best.pth'))
            print(f"★ 保存最佳模型, Dice: {best_dice:.4f}")

        # 保存最新模型
        save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'latest.pth'))

    print(f"\n{'='*80}")
    print(f"训练完成! 最佳 Dice: {best_dice:.4f}")
    print(f"{'='*80}")


if __name__ == '__main__':
    train_cs2net()
