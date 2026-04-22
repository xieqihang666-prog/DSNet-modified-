"""
Rolling-UNet 训练脚本
集成到 DSNet 项目，使用汉锋激光条纹数据集

模型: Rolling-UNet (DOR-MLP based)
损失函数: BCEDiceLoss (0.5 * BCE + Dice) - Rolling-UNet原始配置
数据增强: 贝叶斯调优参数（来自UNeXt优化结果）
"""
from thop import profile
import time
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

from models.RollingUNet import Rolling_Unet_S, Rolling_Unet_M, Rolling_Unet_L
from models.RollingUNet import BCEDiceLoss
# from utils.hanfeng_dataset import HanfengDataset
from utils.dataset_crack import CrackDataset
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
    """训练配置 - 使用贝叶斯调优参数"""
    seed = 42
    data_root = r"D:\github\DSNet-main\data\CrackMap"
    train_mode = "train"
    val_mode = "test"

    # ===== 模型配置 =====
    model_variant = 'S'  # 可选: 'S', 'M', 'L'
    num_classes = 1
    input_channels = 3

    # ===== 训练参数（贝叶斯调优最佳参数） =====
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    img_size = 224
    min_lr = 2.2844556850020493e-08

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/rolling_unet"
    log_dir = "./logs/rolling_unet"


def get_transforms(mode='train', img_size=224):
    """
    数据预处理和增强
    - 验证集: 仅 Resize + Normalize
    - 训练集: 使用贝叶斯调优的数据增强参数
    """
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
                mean=[0.65411192, 0.65450679, 0.65057037],
                std=[0.12320096, 0.12405971, 0.12081682],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
    else:
        return Compose([
            Resize(img_size, img_size),
            Normalize(
                mean=[0.65411192, 0.65450679, 0.65057037],
                std=[0.12320096, 0.12405971, 0.12081682],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg):
    """单个epoch的训练"""
    model.train()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    return metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    """验证"""
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)
        loss = criterion(outputs, masks)

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    return metrics


def save_checkpoint(model, optimizer, epoch, best_dice, save_path):
    """保存检查点"""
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
    print(f"Rolling-UNet 训练 - 变体: {cfg.model_variant}")
    print("=" * 80)
    print("模型: Rolling-UNet (DOR-MLP based)")
    print("损失函数: BCEDiceLoss (0.5 * BCE + Dice)")
    print("数据集: 汉锋激光条纹数据集")
    print("数据增强: 贝叶斯调优参数")
    print("=" * 80)

    # 数据集
    train_dataset = CrackDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = CrackDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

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

    # 模型（根据variant选择）
    model_class = {
        'S': Rolling_Unet_S,
        'M': Rolling_Unet_M,
        'L': Rolling_Unet_L
    }[cfg.model_variant]

    model = model_class(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        img_size=cfg.img_size
    ).to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    # 损失函数（使用Rolling-UNet原始BCEDiceLoss）
    criterion = BCEDiceLoss().to(cfg.device)
    print(f"\n使用 BCEDiceLoss (Rolling-UNet 原始配置)")

    # 优化器和调度器
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0

    # 训练循环
    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        # 打印结果
        print(f"\n[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f} | IoU: {train_metrics['iou']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")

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
    main()
