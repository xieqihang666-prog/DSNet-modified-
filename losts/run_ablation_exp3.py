"""
边缘增强解码器消融实验批量运行脚本 (阶段3)

运行所有7个消融实验：
- Exp-3.1: 完整EdgeEnhancedStripeDecoder (Baseline)
- Exp-3.2: 移除Sobel边缘检测分支
- Exp-3.3: 移除高频细节分支
- Exp-3.4: 移除通道注意力
- Exp-3.5: 替换为标准3×3卷积
- Exp-3.6a: 固定Sobel核(不可训练)
- Exp-3.6b: 可训练Sobel核
- Exp-3.7: 完全移除EdgeEnhancedStripeDecoder

使用方法:
    python run_ablation_exp3.py

结果保存在:
    - checkpoints/ablation_exp3/exp3.X/
    - logs/ablation_exp3/exp3.X/
    - results/ablation_exp3/
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
import json
import pandas as pd
from datetime import datetime
import time

# 导入模型和工具
from models.UNeXt.UNeXt_Stripe_MultiScale import UNext_Stripe_MultiScale
from models.UNeXt.EdgeDecoder_Ablation import get_edge_decoder
from utils.hanfeng_dataset import HanfengDataset
from utils.continuity_losses import StripeContinuityLoss
from metrics.metrics import cal_metric

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


# ==================== 配置 ====================

class AblationConfig:
    """消融实验配置"""

    # 随机种子
    seed = 42

    # 数据配置
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    # 模型配置
    num_classes = 1
    input_channels = 3
    img_size = 224

    # 训练配置（使用贝叶斯调优最佳参数）
    batch_size = 8
    num_epochs = 100  # 可以根据需要调整
    learning_rate = 0.0045881565491609705
    weight_decay = 2.6100256506134754e-05
    min_lr = 2.2844556850020493e-08

    # 设备配置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    # 保存配置
    base_save_dir = "./checkpoints/ablation_exp3"
    base_log_dir = "./logs/ablation_exp3"
    results_dir = "./results/ablation_exp3"

    # 连续性损失配置
    use_continuity_loss = True
    loss_bce_weight = 1.0
    loss_dice_weight = 1.0
    loss_topo_weight = 0.7847065437552077
    loss_dir_weight = 0.6051494778125466
    loss_direction = 'vertical'

    # 消融实验配置
    experiments = [
        ('exp3.1', '完整EdgeEnhancedStripeDecoder (Baseline)'),
        ('exp3.2', '移除Sobel边缘检测分支'),
        ('exp3.3', '移除高频细节分支'),
        ('exp3.4', '移除通道注意力'),
        ('exp3.5', '替换为标准3×3卷积'),
        ('exp3.6a', '固定Sobel核(不可训练)'),
        ('exp3.6b', '可训练Sobel核'),
        ('exp3.7', '完全移除EdgeEnhancedStripeDecoder'),
    ]


# ==================== 工具函数 ====================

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


def get_transforms(mode='train', img_size=224):
    """获取数据增强transforms"""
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


def create_model_with_decoder(exp_name, cfg):
    """创建带有指定解码器的模型"""

    # 首先创建基础模型
    model = UNext_Stripe_MultiScale(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        embed_dims=[16, 32, 128, 160, 256],
        img_size=cfg.img_size
    )

    # 替换decoder5为指定的消融配置
    model.decoder5 = get_edge_decoder(exp_name, in_channels=16, out_channels=16)

    return model


# ==================== 训练函数 ====================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg):
    """训练一个epoch"""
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

        # 计算损失
        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)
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

        # 更新进度条
        if cfg.use_continuity_loss:
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'Dice': f'{dice:.4f}',
                'topo': f'{loss_dict.get("topo", 0):.3f}',
                'dir': f'{loss_dict.get("dir", 0):.3f}'
            })
        else:
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

    # 计算平均指标
    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    if cfg.use_continuity_loss:
        for key in loss_details:
            if loss_details[key]:
                metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    """验证函数"""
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

    # 计算平均指标
    metrics = {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }

    if cfg.use_continuity_loss:
        for key in loss_details:
            if loss_details[key]:
                metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


# ==================== 测试函数 ====================

@torch.no_grad()
def test_model(model, dataloader, device):
    """测试模型性能"""
    model.eval()
    ious, dices, f1s = [], [], []

    pbar = tqdm(dataloader, desc='Testing')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({'Dice': f'{dice:.4f}', 'IoU': f'{iou:.4f}'})

    # 返回测试结果
    results = {
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s),
        'iou_std': np.std(ious),
        'dice_std': np.std(dices),
        'f1_std': np.std(f1s)
    }

    return results


# ==================== 单个实验训练 ====================

def train_single_experiment(exp_name, exp_desc, cfg):
    """训练单个消融实验"""

    print(f"\n{'='*80}")
    print(f"开始实验: {exp_name} - {exp_desc}")
    print(f"{'='*80}\n")

    # 创建保存目录
    save_dir = os.path.join(cfg.base_save_dir, exp_name)
    log_dir = os.path.join(cfg.base_log_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 设置随机种子
    worker_init_fn = seed_everything(cfg.seed)

    # 创建数据集
    print("加载数据集...")
    train_dataset = HanfengDataset(
        cfg.data_root,
        mode=cfg.train_mode,
        transform=get_transforms('train', cfg.img_size)
    )
    val_dataset = HanfengDataset(
        cfg.data_root,
        mode=cfg.val_mode,
        transform=get_transforms('val', cfg.img_size)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=worker_init_fn,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True
    )

    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")

    # 创建模型
    print(f"\n创建模型 ({exp_name})...")
    model = create_model_with_decoder(exp_name, cfg)
    model = model.to(cfg.device)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    decoder5_params = sum(p.numel() for p in model.decoder5.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"Decoder5参数: {decoder5_params:,}")

    # 创建损失函数
    if cfg.use_continuity_loss:
        criterion = StripeContinuityLoss(
            bce_weight=cfg.loss_bce_weight,
            dice_weight=cfg.loss_dice_weight,
            topo_weight=cfg.loss_topo_weight,
            dir_weight=cfg.loss_dir_weight,
            direction=cfg.loss_direction
        )
    else:
        from torch.nn import BCEWithLogitsLoss
        criterion = BCEWithLogitsLoss()

    # 创建优化器和学习率调度器
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.num_epochs,
        eta_min=cfg.min_lr
    )

    # 训练历史记录
    history = {
        'train_loss': [], 'train_dice': [], 'train_iou': [], 'train_f1': [],
        'val_loss': [], 'val_dice': [], 'val_iou': [], 'val_f1': [],
        'lr': []
    }

    best_dice = 0.0
    best_epoch = 0
    start_time = time.time()

    # 训练循环
    print(f"\n开始训练...")
    for epoch in range(cfg.num_epochs):
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer,
            cfg.device, epoch, cfg
        )

        # 验证
        val_metrics = validate(
            model, val_loader, criterion,
            cfg.device, epoch, cfg
        )

        # 更新学习率
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        # 记录历史
        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['dice'])
        history['train_iou'].append(train_metrics['iou'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        history['val_iou'].append(val_metrics['iou'])
        history['val_f1'].append(val_metrics['f1'])
        history['lr'].append(current_lr)

        # 打印结果
        print(f"\n[Epoch {epoch+1}/{cfg.num_epochs}]")
        print(f"Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}, "
              f"IoU: {train_metrics['iou']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}, "
              f"IoU: {val_metrics['iou']:.4f}, F1: {val_metrics['f1']:.4f}")
        print(f"LR: {current_lr:.2e}")

        # 保存最佳模型
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_dice': best_dice,
                'exp_name': exp_name
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"✓ 保存最佳模型 (Dice: {best_dice:.4f})")

        # 定期保存checkpoint
        if (epoch + 1) % 20 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(save_dir, f'checkpoint_epoch{epoch+1}.pth'))

    # 训练结束
    train_time = time.time() - start_time
    print(f"\n训练完成!")
    print(f"最佳Dice: {best_dice:.4f} (Epoch {best_epoch})")
    print(f"训练时间: {train_time/60:.2f} 分钟")

    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(log_dir, 'training_history.csv'), index=False)

    # 测试最佳模型
    print(f"\n测试最佳模型...")
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])

    test_results = test_model(model, val_loader, cfg.device)

    print(f"\n测试结果:")
    print(f"Dice: {test_results['dice']:.4f} ± {test_results['dice_std']:.4f}")
    print(f"IoU:  {test_results['iou']:.4f} ± {test_results['iou_std']:.4f}")
    print(f"F1:   {test_results['f1']:.4f} ± {test_results['f1_std']:.4f}")

    # 返回结果
    results = {
        'exp_name': exp_name,
        'exp_desc': exp_desc,
        'best_epoch': best_epoch,
        'best_val_dice': best_dice,
        'test_dice': test_results['dice'],
        'test_dice_std': test_results['dice_std'],
        'test_iou': test_results['iou'],
        'test_iou_std': test_results['iou_std'],
        'test_f1': test_results['f1'],
        'test_f1_std': test_results['f1_std'],
        'total_params': total_params,
        'trainable_params': trainable_params,
        'decoder5_params': decoder5_params,
        'train_time_minutes': train_time / 60
    }

    # 保存实验结果
    with open(os.path.join(log_dir, 'experiment_results.json'), 'w') as f:
        json.dump(results, f, indent=4)

    return results


# ==================== 批量运行实验 ====================

def run_all_experiments():
    """批量运行所有消融实验"""

    cfg = AblationConfig()

    print(f"\n{'='*80}")
    print(f"边缘增强解码器消融实验 (阶段3)")
    print(f"{'='*80}")
    print(f"设备: {cfg.device}")
    print(f"训练轮数: {cfg.num_epochs}")
    print(f"批次大小: {cfg.batch_size}")
    print(f"实验数量: {len(cfg.experiments)}")
    print(f"{'='*80}\n")

    # 创建结果目录
    os.makedirs(cfg.results_dir, exist_ok=True)

    # 存储所有实验结果
    all_results = []

    # 依次运行每个实验
    for exp_name, exp_desc in cfg.experiments:
        try:
            results = train_single_experiment(exp_name, exp_desc, cfg)
            all_results.append(results)

            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"\n❌ 实验 {exp_name} 失败: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # 保存汇总结果
    print(f"\n{'='*80}")
    print(f"所有实验完成! 生成汇总报告...")
    print(f"{'='*80}\n")

    # 创建结果表格
    results_df = pd.DataFrame(all_results)

    # 按测试Dice排序
    results_df = results_df.sort_values('test_dice', ascending=False)

    # 保存为CSV
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(cfg.results_dir, f'ablation_results_{timestamp}.csv')
    results_df.to_csv(csv_path, index=False)

    # 打印汇总表格
    print("\n" + "="*120)
    print("消融实验结果汇总")
    print("="*120)
    print(f"{'实验编号':<10} {'描述':<35} {'测试Dice':<15} {'测试IoU':<15} {'参数量':<12} {'训练时间(分钟)'}")
    print("-"*120)

    for _, row in results_df.iterrows():
        print(f"{row['exp_name']:<10} {row['exp_desc']:<35} "
              f"{row['test_dice']:.4f}±{row['test_dice_std']:.4f}  "
              f"{row['test_iou']:.4f}±{row['test_iou_std']:.4f}  "
              f"{row['trainable_params']:<12,} {row['train_time_minutes']:.1f}")

    print("="*120)

    # 找出最佳配置
    best_exp = results_df.iloc[0]
    print(f"\n最佳配置: {best_exp['exp_name']} - {best_exp['exp_desc']}")
    print(f"测试Dice: {best_exp['test_dice']:.4f} ± {best_exp['test_dice_std']:.4f}")
    print(f"参数量: {best_exp['trainable_params']:,}")

    # 保存汇总JSON
    summary = {
        'timestamp': timestamp,
        'best_experiment': {
            'name': best_exp['exp_name'],
            'description': best_exp['exp_desc'],
            'test_dice': float(best_exp['test_dice']),
            'test_dice_std': float(best_exp['test_dice_std']),
            'test_iou': float(best_exp['test_iou']),
            'trainable_params': int(best_exp['trainable_params'])
        },
        'all_results': all_results
    }

    json_path = os.path.join(cfg.results_dir, f'ablation_summary_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\n结果已保存:")
    print(f"- CSV: {csv_path}")
    print(f"- JSON: {json_path}")
    print(f"\n{'='*80}\n")

    return results_df


# ==================== 主函数 ====================

def main():
    """主函数"""
    results_df = run_all_experiments()
    return results_df


if __name__ == "__main__":
    main()
