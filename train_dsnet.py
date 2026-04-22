"""
DSNet 训练脚本 - Hanfeng 焊缝数据集
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

from models.DSNet.DSNet import DSNet
from utils.hanfeng_dataset import HanfengDataset
from utils.losses import BCEDiceLoss
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise,
    Rotate, ShiftScaleRotate
)
from albumentations.pytorch import ToTensorV2


class Config:
    """训练配置"""
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    num_classes = 1
    input_channels = 3
    embed_dims = [16, 24, 40, 80, 112]

    batch_size = 8
    num_epochs = 100
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    img_size = 256

    warmup_epochs = 5
    min_lr = 2.2844556850020493e-08

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0
    pin_memory = False

    save_dir = "./checkpoints/dsnet"
    log_dir = "./logs/dsnet"
    save_interval = 50
    resume = None
    print_freq = 10


def get_transforms(mode='train', img_size=512):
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
                var_limit=(10, 20),           # aug_noise_var_max = 20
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
    model.train()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'IoU': f'{iou:.4f}', 'Dice': f'{dice:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious), 'dice': np.mean(dices), 'f1': np.mean(f1s)}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)
        loss = criterion(outputs, masks)
        iou, dice, f1 = cal_metric(outputs, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'IoU': f'{iou:.4f}', 'Dice': f'{dice:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious), 'dice': np.mean(dices), 'f1': np.mean(f1s)}


def save_checkpoint(model, optimizer, epoch, best_dice, save_path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
    }, save_path)


def plot_training_curves(history, save_dir, model_name='DSNet'):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'{model_name} Training Curves', fontsize=16, fontweight='bold')

    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, history['train_iou'], 'b-', label='Train IoU')
    axes[0, 1].plot(epochs, history['val_iou'], 'r-', label='Val IoU')
    axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('IoU')
    axes[0, 1].set_title('IoU'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history['train_dice'], 'b-', label='Train Dice')
    axes[1, 0].plot(epochs, history['val_dice'], 'r-', label='Val Dice')
    axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('Dice')
    axes[1, 0].set_title('Dice'); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history['train_f1'], 'b-', label='Train F1')
    axes[1, 1].plot(epochs, history['val_f1'], 'r-', label='Val F1')
    axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('F1')
    axes[1, 1].set_title('F1'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_name}_training_curves.png'), dpi=150)
    plt.close()


def main():
    cfg = Config()
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print("DSNet 训练 - Hanfeng 焊缝数据集")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"图像尺寸: {cfg.img_size}x{cfg.img_size}")
    print(f"Batch Size: {cfg.batch_size}")
    print(f"训练轮数: {cfg.num_epochs}")
    print("=" * 80)

    # 数据集
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = HanfengDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # 模型
    model = DSNet(num_classes=cfg.num_classes, input_channels=cfg.input_channels, embed_dims=cfg.embed_dims).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    criterion = BCEDiceLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    start_epoch, best_dice = 0, 0.0
    history = {'train_loss': [], 'train_iou': [], 'train_dice': [], 'train_f1': [],
               'val_loss': [], 'val_iou': [], 'val_dice': [], 'val_f1': []}

    for epoch in range(start_epoch, cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        print(f"\n[Train] Loss: {train_metrics['loss']:.4f} | IoU: {train_metrics['iou']:.4f} | Dice: {train_metrics['dice']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | IoU: {val_metrics['iou']:.4f} | Dice: {val_metrics['dice']:.4f}")

        for k in ['loss', 'iou', 'dice', 'f1']:
            history[f'train_{k}'].append(train_metrics[k])
            history[f'val_{k}'].append(val_metrics[k])

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'best.pth'))
            print(f"保存最佳模型, Dice: {best_dice:.4f}")

        save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'latest.pth'))

    print(f"\n训练完成! 最佳 Dice: {best_dice:.4f}")
    np.savez(os.path.join(cfg.log_dir, 'training_history.npz'), **history)
    plot_training_curves(history, cfg.log_dir, 'DSNet')


if __name__ == '__main__':
    main()
