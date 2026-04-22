"""
Segmenter 训练脚本 - Hanfeng 焊缝数据集
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

from models.Segmenter import Segmenter
from models.Segmenter.segmenter import create_segmenter_tiny, create_segmenter_small
from utils.hanfeng_dataset import HanfengDataset
from utils.losses import BCEDiceLoss
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


class Config:
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    num_classes = 1
    batch_size = 4
    num_epochs = 150
    learning_rate = 1e-3
    weight_decay = 1e-4
    img_size = 224
    min_lr = 1e-6

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/Segmenter"
    log_dir = "./logs/Segmenter"

    # Model config
    model_type = 'tiny'  # 'tiny' or 'small'


def get_transforms(mode='train', img_size=512):
    if mode == 'train':
        return Compose([
            Resize(img_size, img_size),
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.3),
            Rotate(limit=15, p=0.3),
            RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            GaussNoise(var_limit=(10, 30), p=0.2),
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

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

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
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print("Segmenter 训练 - Hanfeng 焊缝数据集")
    print("=" * 80)

    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = HanfengDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # Create model
    if cfg.model_type == 'tiny':
        # 使用linear decoder更适合单类别分割
        from models.Segmenter.segmenter import Segmenter
        model = Segmenter(
            image_size=(cfg.img_size, cfg.img_size),
            patch_size=16,
            n_cls=cfg.num_classes,
            d_model=192,
            n_layers=6,
            n_heads=3,
            d_ff=768,
            dropout=0.0,
            drop_path_rate=0.1,
            decoder_type='linear',  # 使用linear decoder
            decoder_layers=2,
        )
    else:
        model = create_segmenter_small(num_classes=cfg.num_classes, img_size=cfg.img_size)

    model = model.to(cfg.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = BCEDiceLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0

    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        print(f"[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f}")

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'best.pth'))
            print(f"保存最佳模型, Dice: {best_dice:.4f}")

        save_checkpoint(model, optimizer, epoch, best_dice, os.path.join(cfg.save_dir, 'latest.pth'))

    print(f"\n训练完成! 最佳 Dice: {best_dice:.4f}")


if __name__ == '__main__':
    main()
