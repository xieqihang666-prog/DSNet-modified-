"""
模块消融实验 - 一键运行脚本

4个核心实验：
1. Exp-1: 完整模型 (StripeBlock + OverlapPatch)
2. Exp-2: 只有StripeBlock
3. Exp-3: 只有OverlapPatch
4. Exp-4: 标准UNet (都无)

使用方法：
python run_module_ablation_all.py --mode train_test  # 训练+测试
python run_module_ablation_all.py --mode train       # 只训练
python run_module_ablation_all.py --mode test        # 只测试
python run_module_ablation_all.py --mode analyze     # 只分析
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import argparse
import json
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import cv2

# 导入模型和配置
from models.UNeXt.UNeXt_Module_Ablation import UNext_Module_Ablation
from ablation_configs.module_ablation_configs import get_all_module_experiments

# 导入训练工具
from utils.hanfeng_dataset import HanfengDataset
from utils.continuity_losses import StripeContinuityLoss
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


def seed_everything(seed=42):
    """设置随机种子"""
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
    """训练配置"""
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"
    test_mode = "testval"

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

    # 损失函数配置
    use_continuity_loss = True
    loss_bce_weight = 1.0
    loss_dice_weight = 1.0
    loss_topo_weight = 0.7847065437552077
    loss_dir_weight = 0.6051494778125466
    loss_direction = 'vertical'

    ablation_root_dir = "./ablation_results/module_ablation"
    save_visualizations = True
    num_vis_samples = 10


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


# ==================== 训练函数 ====================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg, exp_name):
    model.train()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'[{exp_name}] Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)
        else:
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

    return {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg, exp_name):
    model.eval()
    losses, ious, dices, f1s = [], [], [], []

    pbar = tqdm(dataloader, desc=f'[{exp_name}] Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)
        else:
            loss = criterion(outputs, masks)

        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    return {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }


def train_experiment(exp_id, module_config, cfg):
    """训练单个实验"""
    worker_init_fn = seed_everything(cfg.seed)

    exp_dir = os.path.join(cfg.ablation_root_dir, module_config.exp_name)
    save_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 保存配置
    with open(os.path.join(exp_dir, "config.json"), 'w', encoding='utf-8') as f:
        json.dump({
            'exp_id': exp_id,
            'exp_name': module_config.exp_name,
            'description': module_config.description,
            'config': module_config.to_dict(),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"训练: {module_config.description}")
    print("=" * 80)
    print(f"StripeConvBlock: {'✅' if module_config.use_stripe_conv_block else '❌'}")
    print(f"OverlapPatchEmbed: {'✅' if module_config.use_overlap_patch_embed else '❌'}")
    print("=" * 80)

    # 数据集
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = HanfengDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,
                           num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # 模型
    model = UNext_Module_Ablation(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        config=module_config
    ).to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    # 损失函数
    if cfg.use_continuity_loss:
        criterion = StripeContinuityLoss(
            use_bce=True, use_dice=True, use_topo=True, use_dir=True, use_conn=False,
            bce_weight=cfg.loss_bce_weight, dice_weight=cfg.loss_dice_weight,
            topo_weight=cfg.loss_topo_weight, dir_weight=cfg.loss_dir_weight,
            direction=cfg.loss_direction
        ).to(cfg.device)
    else:
        from utils.losses import BCEDiceLoss
        criterion = BCEDiceLoss().to(cfg.device)

    # 优化器
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)

    best_dice = 0.0
    history = {'train_loss': [], 'train_dice': [], 'train_iou': [],
               'val_loss': [], 'val_dice': [], 'val_iou': []}

    # 训练循环
    for epoch in range(cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer,
                                       cfg.device, epoch, cfg, module_config.exp_name)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch,
                              cfg, module_config.exp_name)
        scheduler.step()

        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['dice'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        history['val_iou'].append(val_metrics['iou'])

        print(f"\n[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f}")

        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
            }, os.path.join(save_dir, 'best.pth'))
            print(f"★ 保存最佳模型, Dice: {best_dice:.4f}")

    # 保存训练历史
    with open(os.path.join(log_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    # 保存摘要
    with open(os.path.join(exp_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'exp_id': exp_id,
            'exp_name': module_config.exp_name,
            'description': module_config.description,
            'best_dice': best_dice,
            'total_params': total_params,
        }, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"{module_config.exp_name} 训练完成! 最佳Dice: {best_dice:.4f}")
    print(f"{'='*80}")

    return best_dice


# ==================== 测试函数 ====================

@torch.no_grad()
def test_experiment(exp_id, module_config, cfg):
    """测试单个实验"""
    exp_dir = os.path.join(cfg.ablation_root_dir, module_config.exp_name)
    checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    if not os.path.exists(checkpoint_path):
        print(f"警告: 未找到checkpoint: {checkpoint_path}")
        return None

    print("\n" + "=" * 80)
    print(f"测试: {module_config.description}")
    print("=" * 80)

    # 数据集
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_transforms('val', cfg.img_size))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # 模型
    model = UNext_Module_Ablation(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        config=module_config
    ).to(cfg.device)

    checkpoint = torch.load(checkpoint_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"加载checkpoint: epoch {checkpoint['epoch']}, 训练最佳Dice: {checkpoint['best_dice']:.4f}")

    ious, dices, f1s = [], [], []
    precisions, recalls = [], []

    # 可视化目录
    vis_dir = os.path.join(exp_dir, "visualizations")
    if cfg.save_visualizations:
        os.makedirs(vis_dir, exist_ok=True)
    vis_count = 0

    pbar = tqdm(test_loader, desc=f'[{module_config.exp_name}] Testing')
    for images, masks, meta in pbar:
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)

        outputs = model(images)

        iou, dice, f1 = cal_metric(outputs, masks)
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pred_binary = (torch.sigmoid(outputs) > 0.5).float()
        true_positive = (pred_binary * masks).sum().item()
        false_positive = (pred_binary * (1 - masks)).sum().item()
        false_negative = ((1 - pred_binary) * masks).sum().item()

        precision = true_positive / (true_positive + false_positive + 1e-8)
        recall = true_positive / (true_positive + false_negative + 1e-8)
        precisions.append(precision)
        recalls.append(recall)

        pbar.set_postfix({'Dice': f'{dice:.4f}', 'IoU': f'{iou:.4f}'})

        # 保存可视化
        if cfg.save_visualizations and vis_count < cfg.num_vis_samples:
            for i in range(images.shape[0]):
                if vis_count >= cfg.num_vis_samples:
                    break

                pred_mask = torch.sigmoid(outputs[i, 0]).cpu().numpy()
                pred_binary_np = (pred_mask > 0.5).astype(np.uint8) * 255

                true_mask = masks[i, 0].cpu().numpy()
                true_binary_np = (true_mask > 0.5).astype(np.uint8) * 255

                comparison = np.hstack([true_binary_np, pred_binary_np])
                cv2.imwrite(os.path.join(vis_dir, f"comparison_{vis_count:03d}.png"), comparison)
                vis_count += 1

    metrics = {
        'iou': float(np.mean(ious)),
        'dice': float(np.mean(dices)),
        'f1': float(np.mean(f1s)),
        'precision': float(np.mean(precisions)),
        'recall': float(np.mean(recalls)),
        'iou_std': float(np.std(ious)),
        'dice_std': float(np.std(dices)),
    }

    # 保存测试结果
    with open(os.path.join(exp_dir, 'test_results.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'exp_id': exp_id,
            'exp_name': module_config.exp_name,
            'description': module_config.description,
            'metrics': metrics,
        }, f, indent=4, ensure_ascii=False)

    print("\n测试结果:")
    print(f"  Dice: {metrics['dice']:.4f} ± {metrics['dice_std']:.4f}")
    print(f"  IoU:  {metrics['iou']:.4f} ± {metrics['iou_std']:.4f}")
    print(f"  F1:   {metrics['f1']:.4f}")
    print("=" * 80)

    return metrics


# ==================== 分析函数 ====================

def analyze_results(cfg):
    """分析所有实验结果"""
    print("\n" + "=" * 80)
    print("分析实验结果")
    print("=" * 80)

    results = {}
    ablation_root = Path(cfg.ablation_root_dir)

    # 读取所有结果
    for exp_dir in ablation_root.glob("module_exp_*"):
        if not exp_dir.is_dir():
            continue

        test_result_path = exp_dir / 'test_results.json'
        if test_result_path.exists():
            with open(test_result_path, 'r', encoding='utf-8') as f:
                result = json.load(f)
                results[result['exp_id']] = result

    if not results:
        print("错误: 未找到测试结果")
        return

    # 生成2×2消融矩阵表格
    print("\n模块消融实验结果 (2×2矩阵):")
    print("=" * 80)

    data = []
    for exp_id in sorted(results.keys()):
        result = results[exp_id]
        metrics = result['metrics']
        data.append({
            '实验ID': exp_id,
            '实验名称': result['exp_name'],
            '描述': result['description'],
            'Dice': metrics['dice'],
            'IoU': metrics['iou'],
            'F1': metrics['f1'],
        })

    df = pd.DataFrame(data)

    # 打印表格
    print(f"\n{'实验ID':<20} {'描述':<40} {'Dice':<10} {'IoU':<10} {'F1':<10}")
    print("-" * 90)
    for _, row in df.iterrows():
        print(f"{row['实验ID']:<20} {row['描述']:<40} {row['Dice']:<10.4f} {row['IoU']:<10.4f} {row['F1']:<10.4f}")

    # 保存CSV
    analysis_dir = os.path.join(cfg.ablation_root_dir, 'analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    csv_path = os.path.join(analysis_dir, 'module_ablation_results.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n表格已保存: {csv_path}")

    # 生成2×2矩阵可视化
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 提取Dice分数构建矩阵
    dice_matrix = np.zeros((2, 2))
    labels = [['', ''], ['', '']]

    for _, row in df.iterrows():
        exp_name = row['实验名称']
        dice = row['Dice']

        if 'baseline' in exp_name:
            dice_matrix[0, 0] = dice
            labels[0][0] = f"Exp-1\n{dice:.4f}"
        elif 'no_overlap' in exp_name:
            dice_matrix[0, 1] = dice
            labels[0][1] = f"Exp-2\n{dice:.4f}"
        elif 'no_stripeblock' in exp_name:
            dice_matrix[1, 0] = dice
            labels[1][0] = f"Exp-3\n{dice:.4f}"
        elif 'standard_unet' in exp_name:
            dice_matrix[1, 1] = dice
            labels[1][1] = f"Exp-4\n{dice:.4f}"

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(dice_matrix, cmap='YlGnBu', aspect='auto', vmin=0.80, vmax=0.90)

    # 设置标签
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['✅ OverlapPatch', '❌ OverlapPatch'])
    ax.set_yticklabels(['✅ StripeBlock', '❌ StripeBlock'])

    # 标注数值
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, labels[i][j],
                          ha="center", va="center", color="black", fontsize=14, fontweight='bold')

    ax.set_title('Module Ablation Results (Dice Score)', fontsize=16, fontweight='bold', pad=20)
    plt.colorbar(im, ax=ax, label='Dice Score')

    matrix_path = os.path.join(analysis_dir, 'ablation_matrix.png')
    plt.tight_layout()
    plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
    print(f"矩阵图已保存: {matrix_path}")
    plt.close()

    # 生成关键发现
    print("\n" + "=" * 80)
    print("关键发现:")
    print("=" * 80)

    exp1_dice = results['module_exp_1']['metrics']['dice']  # Baseline
    exp2_dice = results['module_exp_2']['metrics']['dice']  # No Overlap
    exp3_dice = results['module_exp_3']['metrics']['dice']  # No StripeBlock
    exp4_dice = results['module_exp_4']['metrics']['dice']  # Standard UNet

    print(f"\n1. OverlapPatchEmbed的作用:")
    print(f"   Exp-1 (有) vs Exp-2 (无): {exp1_dice:.4f} vs {exp2_dice:.4f}")
    print(f"   性能变化: {((exp1_dice - exp2_dice) / exp2_dice * 100):.2f}%")

    print(f"\n2. StripeConvBlock的作用:")
    print(f"   Exp-1 (有) vs Exp-3 (无): {exp1_dice:.4f} vs {exp3_dice:.4f}")
    print(f"   性能变化: {((exp1_dice - exp3_dice) / exp3_dice * 100):.2f}%")

    print(f"\n3. 完整模型 vs 标准UNet:")
    print(f"   Exp-1 vs Exp-4: {exp1_dice:.4f} vs {exp4_dice:.4f}")
    print(f"   性能提升: {((exp1_dice - exp4_dice) / exp4_dice * 100):.2f}%")

    print("\n" + "=" * 80)


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='模块消融实验 - 一键运行')
    parser.add_argument('--mode', type=str, default='train_test',
                       choices=['train', 'test', 'analyze', 'train_test', 'all'],
                       help='运行模式')

    args = parser.parse_args()
    cfg = Config()
    os.makedirs(cfg.ablation_root_dir, exist_ok=True)

    # 获取所有实验配置
    all_experiments = get_all_module_experiments()

    if args.mode in ['train', 'train_test', 'all']:
        print("\n" + "=" * 80)
        print("开始训练 4个模块消融实验")
        print("=" * 80)

        for i, (exp_id, module_config) in enumerate(all_experiments.items(), 1):
            print(f"\n>>> 训练进度: {i}/4 <<<")
            train_experiment(exp_id, module_config, cfg)

    if args.mode in ['test', 'train_test', 'all']:
        print("\n" + "=" * 80)
        print("开始测试 4个模块消融实验")
        print("=" * 80)

        for i, (exp_id, module_config) in enumerate(all_experiments.items(), 1):
            print(f"\n>>> 测试进度: {i}/4 <<<")
            test_experiment(exp_id, module_config, cfg)

    if args.mode in ['analyze', 'all']:
        analyze_results(cfg)

    print("\n" + "=" * 80)
    print("所有任务完成!")
    print(f"结果保存在: {cfg.ablation_root_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
