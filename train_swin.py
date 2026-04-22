"""
Swin Transformer 训练脚本 - Hanfeng 焊缝数据集

使用 SwinTransformer 原始骨干（swin_transformer.py），接管空间特征后接轻量解码器做二值分割。
骨干: patch_embed → layers → norm → (B, L, C)，绕过 avgpool+head
解码: reshape → Conv+BN+ReLU+Upsample × 3 → (B, 1, H, W)
损失: BCEDiceLoss（与其他模型控制变量保持一致）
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

from models.SwinTransformer.swin_transformer import SwinTransformer
from utils.hanfeng_dataset import HanfengDataset
from utils.losses import BCEDiceLoss
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────────────────────────────────────
# SwinTransformer 分割封装
# ─────────────────────────────────────────────────────────────────────────────
class SwinSegmentation(nn.Module):
    """
    SwinTransformer 骨干 + 轻量分割解码器。
    img_size=224, patch_size=4 → 骨干输出 7×7 特征 → 解码至 224×224。
    上采样路径: 7 →(×4)→ 28 →(×4)→ 112 →(×2)→ 224
    """
    # Swin-Tiny 配置
    CONFIGS = {
        'tiny':  dict(embed_dim=96,  depths=[2, 2,  6, 2], num_heads=[3, 6, 12, 24], window_size=7),
        'small': dict(embed_dim=96,  depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24], window_size=7),
        'base':  dict(embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], window_size=7),
    }

    def __init__(self, variant='tiny', img_size=224, num_classes=1):
        super().__init__()
        cfg = self.CONFIGS[variant]
        self.img_size = img_size

        # 使用 num_classes=0 → head = Identity（不影响骨干权重结构）
        self.backbone = SwinTransformer(
            img_size=img_size,
            patch_size=4,
            in_chans=3,
            num_classes=0,
            embed_dim=cfg['embed_dim'],
            depths=cfg['depths'],
            num_heads=cfg['num_heads'],
            window_size=cfg['window_size'],
            mlp_ratio=4.,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.1,
            norm_layer=nn.LayerNorm,
            ape=False,
            patch_norm=True,
            use_checkpoint=False,
        )

        # 骨干最终特征维度: embed_dim × 2^(num_layers-1)
        num_features = int(cfg['embed_dim'] * 2 ** (len(cfg['depths']) - 1))

        # 解码器: 7→28→112→224
        self.decoder = nn.Sequential(
            nn.Conv2d(num_features, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x):
        B, _, H, W = x.shape
        # 骨干提取特征，绕过 avgpool + head
        feat = self.backbone.patch_embed(x)            # (B, L0, C0)
        if self.backbone.ape:
            feat = feat + self.backbone.absolute_pos_embed
        feat = self.backbone.pos_drop(feat)
        for layer in self.backbone.layers:
            feat = layer(feat)                         # (B, L, C)  L = (H/32)^2
        feat = self.backbone.norm(feat)                # (B, L, C)

        # 恢复 2D 空间维度
        h, w = H // 32, W // 32
        feat = feat.transpose(1, 2).reshape(B, -1, h, w)  # (B, C, H/32, W/32)

        return self.decoder(feat)                      # (B, num_classes, H, W)


# ─────────────────────────────────────────────────────────────────────────────
def seed_everything(seed=42):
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

    num_classes = 1
    input_channels = 3
    variant = 'tiny'      # 'tiny' | 'small' | 'base'

    # ===== 训练超参数 =====
    # SwinTransformer 骨干对学习率敏感，需使用比 CNN 低一个数量级的 LR
    # 解码器可使用更高 LR，通过参数组差异学习率分别控制
    batch_size = 8
    num_epochs = 100
    backbone_lr = 1e-4              # 骨干学习率（Swin 推荐 5e-5 ~ 2e-4）
    decoder_lr  = 5e-4              # 解码器学习率
    weight_decay = 2.6100256506134754e-05
    img_size = 224
    min_lr = 1e-6

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    save_dir = "./checkpoints/SwinTransformer"
    log_dir  = "./logs/SwinTransformer"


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
        masks  = masks.to(device).permute(0, 3, 1, 2)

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

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}', 'IoU': f'{iou:.4f}'})

    return {'loss': np.mean(losses), 'iou': np.mean(ious), 'dice': np.mean(dices), 'f1': np.mean(f1s)}


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks  = masks.to(device).permute(0, 3, 1, 2)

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
    worker_init_fn = seed_everything(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print(f"Swin Transformer 训练 - Hanfeng 焊缝数据集 (Swin-{cfg.variant})")
    print("=" * 80)
    print(f"图像尺寸: {cfg.img_size}x{cfg.img_size} | 变体: {cfg.variant}")
    print(f"Batch Size: {cfg.batch_size} | 骨干LR: {cfg.backbone_lr} | 解码器LR: {cfg.decoder_lr} | 轮数: {cfg.num_epochs}")
    print("=" * 80)

    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset   = HanfengDataset(cfg.data_root, cfg.val_mode,   get_transforms('val',   cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)} 样本 | 验证集: {len(val_dataset)} 样本")

    model = SwinSegmentation(variant=cfg.variant, img_size=cfg.img_size,
                             num_classes=cfg.num_classes).to(cfg.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = BCEDiceLoss()

    # 差异学习率：骨干用小 LR，解码器用大 LR
    optimizer = AdamW([
        {'params': model.backbone.parameters(), 'lr': cfg.backbone_lr},
        {'params': model.decoder.parameters(),  'lr': cfg.decoder_lr},
    ], weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0

    print("\n" + "=" * 80)
    print("开始训练...")
    print("=" * 80)

    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch, cfg)
        val_metrics   = validate(model, val_loader, criterion, cfg.device, epoch, cfg)
        scheduler.step()

        bb_lr  = optimizer.param_groups[0]['lr']
        dec_lr = optimizer.param_groups[1]['lr']
        print(f"\n[Epoch {epoch+1}/{cfg.num_epochs}] backbone_LR: {bb_lr:.2e} | decoder_LR: {dec_lr:.2e}")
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
