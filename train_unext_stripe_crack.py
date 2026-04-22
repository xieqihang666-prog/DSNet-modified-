"""
UNeXt-Stripe 训练脚本 - 带连续性增强
增强激光条纹预测的连续性，避免断裂
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
# from models.UNeXt.Custom_Symmetric_UNet_Lightweight_ImageFmt import CustomSymmetricUNetLightweight as UNext_Stripe
from models.UNeXt.SLE_UNet import SLEUNet as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_A_NoShift import AblationA_NoShift as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_B_SimpleEdgeDecoder import AblationB_SimpleEdgeDecoder as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_C_EdgeDecoderNoAttention import AblationC_EdgeDecoderNoAttention as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_D_SingleBranchEdge import AblationD_SingleBranchEdge as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_E_NoSkipConnection import AblationE_NoSkipConnection as UNext_Stripe 
# from models.UNeXt.ablation_exp.Ablation_F_StdConv import AblationF_StdConv as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_G_NoMLP import AblationG_NoMLP as UNext_Stripe
# from utils.hanfeng_dataset import HanfengDataset
from utils.dataset_crack import CrackDataset
# from utils.dataset_drive import DriveDataset    

from utils.continuity_losses import StripeContinuityLoss  # 新的损失函数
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
    data_root = r"D:\github\DSNet-main\data\CrackMap"
    train_mode = "train"
    val_mode = "test"

    # ===== 贝叶斯调优最佳参数 (2025-01 更新) =====
    num_classes = 1
    input_channels = 3
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    img_size = 224
    min_lr = 2.2844556850020493e-08

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    # save_dir = "./checkpoints/unext_Ablation_A_NoShift"
    # log_dir = "./logs/unext_Ablation_A_NoShift"
    
    # save_dir = "./checkpoints/unext_Ablation_B_SimpleEdgeDecoder"
    # log_dir = "./logs/unext_Ablation_B_SimpleEdgeDecoder"

    # save_dir = "./checkpoints/unext_Ablation_C_EdgeDecoderNoAttention"
    # log_dir = "./logs/unext_Ablation_C_EdgeDecoderNoAttention"
    
    # save_dir = "./checkpoints/unext_Ablation_D_SingleBranchEdge"
    # log_dir = "./logs/unext_Ablation_D_SingleBranchEdge"
    # save_dir = "./checkpoints/unext_Ablation_E_NoSkipConnection"
    # log_dir = "./logs/unext_Ablation_E_NoSkipConnection"
    # save_dir = "./checkpoints/unext_Ablation_F_StdConv"
    # log_dir = "./logs/unext_Ablation_F_StdConv"
    # save_dir = "./checkpoints/unext_Ablation_G_NoMLP"
    # log_dir = "./logs/unext_Ablation_G_NoMLP"
    
    save_dir = "./checkpoints/unext_stripe_crack"
    log_dir = "./logs/unext_stripe_crack"
    # ===== 连续性损失配置（贝叶斯调优最佳参数） =====
    use_continuity_loss = True
    loss_bce_weight = 1.0
    loss_dice_weight = 1.0
    loss_topo_weight = 0.7847065437552077
    loss_dir_weight = 0.6051494778125466
    loss_direction = 'vertical'  # 条纹方向（调优结果：vertical）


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
    model.train()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {
        'total': [],
        'bce': [],
        'dice': [],
        'topo': [],
        'dir': []
    }

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)
        outputs = model(images)

        # 计算损失（连续性损失会返回loss和loss_dict）
        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)

            # 记录各项损失
            for key in loss_dict:
                if key in loss_details:
                    loss_details[key].append(loss_dict[key])
        else:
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

        # 显示详细损失
        if cfg.use_continuity_loss:
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'Dice': f'{dice:.4f}',
                'topo': f'{loss_dict.get("topo", 0):.3f}',
                'dir': f'{loss_dict.get("dir", 0):.3f}'
            })
        else:
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    # 计算平均损失
    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    # 添加详细损失
    if cfg.use_continuity_loss:
        for key in loss_details:
            if loss_details[key]:
                metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {
        'total': [],
        'bce': [],
        'dice': [],
        'topo': [],
        'dir': []
    }

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        # 计算损失
        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)

            # 记录各项损失
            for key in loss_dict:
                if key in loss_details:
                    loss_details[key].append(loss_dict[key])
        else:
            loss = criterion(outputs, masks)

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
    if cfg.use_continuity_loss:
        for key in loss_details:
            if loss_details[key]:
                metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


def save_checkpoint(model, optimizer, epoch, best_dice, save_path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
    }, save_path)


def main():
    cfg = Config()
    # 🆕 设置随机种子（必须在最开始！）
    worker_init_fn = seed_everything(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    print("=" * 80)
    print("UNeXt-Stripe 训练 - 带连续性增强")
    print("=" * 80)
    print(f"连续性损失: {'启用' if cfg.use_continuity_loss else '禁用'}")
    if cfg.use_continuity_loss:
        print(f"  - 拓扑损失权重: {cfg.loss_topo_weight}")
        print(f"  - 方向一致性权重: {cfg.loss_dir_weight}")
        print(f"  - 条纹方向: {cfg.loss_direction}")
    print("=" * 80)

    # 数据集
    train_dataset = CrackDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = CrackDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))
    print(f"train_dataset:{train_dataset[0][0].shape}")
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # 模型
    model = UNext_Stripe(num_classes=cfg.num_classes, input_channels=cfg.input_channels).to(cfg.device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 损失函数
    if cfg.use_continuity_loss:
        criterion = StripeContinuityLoss(
            use_bce=True,
            use_dice=True,
            use_topo=True,
            use_dir=True,
            use_conn=False,
            bce_weight=cfg.loss_bce_weight,
            dice_weight=cfg.loss_dice_weight,
            topo_weight=cfg.loss_topo_weight,
            dir_weight=cfg.loss_dir_weight,
            direction=cfg.loss_direction
        )
        criterion = criterion.to(cfg.device)   # 🔴 关键：把 loss 也搬到 GPU
        print(f"\n使用 StripeContinuityLoss (连续性增强)")
    else:
        from utils.losses import BCEDiceLoss
        criterion = BCEDiceLoss().to(cfg.device)  # 移动到设备
        print(f"\n使用 BCEDiceLoss (标准)")

    # 优化器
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

        if cfg.use_continuity_loss:
            print(f"        Topo: {train_metrics.get('loss_topo', 0):.4f} | Dir: {train_metrics.get('loss_dir', 0):.4f}")

        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")

        if cfg.use_continuity_loss:
            print(f"        Topo: {val_metrics.get('loss_topo', 0):.4f} | Dir: {val_metrics.get('loss_dir', 0):.4f}")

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
