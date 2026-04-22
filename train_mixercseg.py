"""
MixerCSeg 训练脚本 - Hanfeng 焊缝数据集

模型: MixerCSeg (VSSEncoder + SRFModule)
骨干: VSSEncoder (VMamba/Mamba-based Visual State Space)
解码器: SRFModule (Spatial Refinement with attention-based upsampling)
损失函数: bce_dice — 原始设计，0.87 * BCEWithLogitsLoss + 0.13 * DiceLoss
          (DiceLoss 接收 sigmoid(logits)，BCEWithLogitsLoss 接收原始 logits)

注意:
  - MixerCSeg 内部使用独立的 'models' 子包，通过 sys.path 隔离导入
  - SRFModule 解码器在初始化时固定输出尺寸，img_size 需与模型初始化一致
  - VSSEncoder 基于 Mamba 架构，使用较低学习率 (5e-4) 以保持训练稳定
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# =====================================================================
# MixerCSeg 路径注册
# MixerCSeg 内部使用独立的 'models' 子包（与项目根目录的 models/ 不同）
# 必须在所有其他导入之前插入，确保内部相对导入链正确解析
# =====================================================================
_MIXERCSEG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'models', 'MixerCSeg')
if _MIXERCSEG_DIR not in sys.path:
    sys.path.insert(0, _MIXERCSEG_DIR)

# MixerCSeg 内部导入（解析至 models/MixerCSeg/models/__init__.py）
from models import build_MixerCSeg

# =====================================================================
# 标准库 & 项目级导入（与 MixerCSeg 内部包不冲突）
# =====================================================================
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
from types import SimpleNamespace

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
    val_mode   = "testval"

    # ===== 模型参数 =====
    input_channels = 3
    # img_size 固定为 512：SRFModule 初始化时绑定 size=(load_width, load_height)
    # 若需要 224x224，可修改此值（需保证被 4 整除，VSSEncoder Stem 步长为 4）
    img_size = 512

    # ===== 原始损失权重（保留 MixerCSeg 原始设计）=====
    BCELoss_ratio  = 0.87
    DiceLoss_ratio = 0.13

    # ===== 训练超参数 =====
    # MixerCSeg 基于 VSSEncoder（Mamba架构），建议使用较低学习率
    # 原始 lr=5e-4，weight_decay=0.01（来自 main.py 默认值）
    batch_size     = 4       # 512×512 输入显存较大，从 8 降至 4
    num_epochs     = 100
    learning_rate  = 5e-4   # Mamba 架构推荐值；若使用贝叶斯值 4.6e-3 可能导致不稳定
    weight_decay   = 0.01
    min_lr         = 1e-6

    device      = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/mixercseg"
    log_dir  = "./logs/mixercseg"


def get_transforms(mode='train', img_size=512):
    """
    数据预处理 pipeline
    增强参数采用贝叶斯调优结果，尺寸使用 MixerCSeg 原始 512x512
    """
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
            Normalize(mean=[0.105, 0.105, 0.105],
                      std=[0.203, 0.203, 0.203],
                      max_pixel_value=255.0),
            ToTensorV2()
        ])
    else:
        return Compose([
            Resize(img_size, img_size),
            Normalize(mean=[0.105, 0.105, 0.105],
                      std=[0.203, 0.203, 0.203],
                      max_pixel_value=255.0),
            ToTensorV2()
        ])


def build_model_and_criterion(cfg):
    """
    通过 build_MixerCSeg 同时构建模型与损失函数
    保留原始 bce_dice 损失：0.87 * BCEWithLogitsLoss + 0.13 * DiceLoss
    """
    model_args = SimpleNamespace(
        device=cfg.device,
        BCELoss_ratio=cfg.BCELoss_ratio,
        DiceLoss_ratio=cfg.DiceLoss_ratio,
        load_width=cfg.img_size,
        load_height=cfg.img_size,
    )
    # build_MixerCSeg 会将 model_args.device 由字符串改为 torch.device
    model, criterion = build_MixerCSeg(model_args)
    return model, criterion


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg):
    model.train()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        # masks: (B, H, W, 1) -> (B, 1, H, W), 归一化至 [0,1]
        masks = masks.to(device).permute(0, 3, 1, 2) / 255.0

        outputs = model(images)            # (B, 1, H, W) 原始 logits
        loss = criterion(outputs, masks)   # bce_dice: logits + float labels

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}',
                          'Dice': f'{dice:.4f}',
                          'IoU':  f'{iou:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious),
            'dice': np.mean(dices),  'f1':  np.mean(f1s)}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2) / 255.0

        outputs = model(images)
        loss = criterion(outputs, masks)
        iou, dice, f1 = cal_metric(outputs, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious),
            'dice': np.mean(dices),  'f1':  np.mean(f1s)}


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
    print("MixerCSeg 训练 - Hanfeng 焊缝数据集")
    print("=" * 80)
    print(f"图像尺寸: {cfg.img_size}x{cfg.img_size}  (SRFModule 固定输出尺寸)")
    print(f"Batch Size: {cfg.batch_size} | LR: {cfg.learning_rate} | 轮数: {cfg.num_epochs}")
    print(f"损失函数: bce_dice  (BCE×{cfg.BCELoss_ratio} + DiceLoss×{cfg.DiceLoss_ratio})")
    print("=" * 80)

    # 数据集
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode,
                                   get_transforms('train', cfg.img_size))
    val_dataset   = HanfengDataset(cfg.data_root, cfg.val_mode,
                                   get_transforms('val', cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers,
                              worker_init_fn=worker_init_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers,
                              worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)} 样本 | 验证集: {len(val_dataset)} 样本")

    # 构建模型与损失（保留原始 bce_dice 损失）
    model, criterion = build_model_and_criterion(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    optimizer = AdamW(model.parameters(),
                      lr=cfg.learning_rate,
                      weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=cfg.num_epochs,
                                  eta_min=cfg.min_lr)

    best_dice = 0.0
    device = cfg.device

    print("\n" + "=" * 80)
    print("开始训练...")
    print("=" * 80)

    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion,
                                        optimizer, device, epoch, cfg)
        val_metrics   = validate(model, val_loader, criterion,
                                 device, epoch, cfg)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n[Epoch {epoch+1}/{cfg.num_epochs}] LR: {current_lr:.2e}")
        print(f"[Train] Loss: {train_metrics['loss']:.4f} | "
              f"Dice: {train_metrics['dice']:.4f} | IoU: {train_metrics['iou']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | "
              f"Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice,
                            os.path.join(cfg.save_dir, 'best.pth'))
            print(f"★ 保存最佳模型, Dice: {best_dice:.4f}")

        save_checkpoint(model, optimizer, epoch, best_dice,
                        os.path.join(cfg.save_dir, 'latest.pth'))
        print("-" * 80)

    print(f"\n{'='*80}")
    print(f"训练完成! 最佳 Dice: {best_dice:.4f}")
    print(f"模型保存在: {cfg.save_dir}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
