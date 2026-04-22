"""
架构组件消融实验 - 自动化训练脚本

支持三个阶段的消融实验：
- 阶段5: StripeConvBlock 消融 (6个实验)
- 阶段6: OverlapPatchEmbed 消融 (5个实验)
- 阶段7: 全卷积架构 消融 (5个实验)

使用方法：
1. 运行所有实验: python run_architecture_ablation.py --mode all
2. 按阶段运行: python run_architecture_ablation.py --stage 5 --mode all
3. 运行单个实验: python run_architecture_ablation.py --mode single --exp_id exp_5_1
4. 运行自定义列表: python run_architecture_ablation.py --mode custom --exp_list exp_5_1,exp_5_2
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

# 导入模型和配置
from models.UNeXt.UNeXt_Architecture_Configurable import UNext_Architecture_Configurable
from ablation_configs.architecture_configs import (
    get_architecture_config,
    Stage5Manager, Stage6Manager, Stage7Manager,
    ArchitectureAblationManager
)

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


class AblationConfig:
    """消融实验训练配置"""
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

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

    ablation_root_dir = "./ablation_results/architecture"


def get_transforms(mode='train', img_size=224):
    """数据增强"""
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


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg, exp_name):
    """训练一个epoch"""
    model.train()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {'total': [], 'bce': [], 'dice': [], 'topo': [], 'dir': []}

    pbar = tqdm(dataloader, desc=f'[{exp_name}] Epoch {epoch+1}/{cfg.num_epochs} [Train]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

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

        iou, dice, f1 = cal_metric(outputs, masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        if cfg.use_continuity_loss:
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'Dice': f'{dice:.4f}',
                'topo': f'{loss_dict.get("topo", 0):.3f}',
                'dir': f'{loss_dict.get("dir", 0):.3f}'
            })
        else:
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'Dice': f'{dice:.4f}'})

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
def validate(model, dataloader, criterion, device, epoch, cfg, exp_name):
    """验证"""
    model.eval()
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {'total': [], 'bce': [], 'dice': [], 'topo': [], 'dir': []}

    pbar = tqdm(dataloader, desc=f'[{exp_name}] Epoch {epoch+1}/{cfg.num_epochs} [Val]')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        if cfg.use_continuity_loss:
            loss, loss_dict = criterion(outputs, masks)
            for key in loss_dict:
                if key in loss_details:
                    loss_details[key].append(loss_dict[key])
        else:
            loss = criterion(outputs, masks)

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

    if cfg.use_continuity_loss:
        for key in loss_details:
            if loss_details[key]:
                metrics[f'loss_{key}'] = np.mean(loss_details[key])

    return metrics


def save_checkpoint(model, optimizer, epoch, best_dice, save_path, arch_config):
    """保存checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
        'arch_config': arch_config.to_dict() if arch_config else None,
    }, save_path)


def train_single_experiment(exp_id, arch_config, cfg, resume=False):
    """训练单个消融实验"""

    worker_init_fn = seed_everything(cfg.seed)

    # 创建实验目录
    exp_dir = os.path.join(cfg.ablation_root_dir, arch_config.exp_name)
    save_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 保存实验配置
    config_path = os.path.join(exp_dir, "config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump({
            'exp_id': exp_id,
            'exp_name': arch_config.exp_name,
            'description': arch_config.description,
            'arch_config': arch_config.to_dict(),
            'training_config': {
                'batch_size': cfg.batch_size,
                'num_epochs': cfg.num_epochs,
                'learning_rate': cfg.learning_rate,
                'weight_decay': cfg.weight_decay,
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }, f, indent=4, ensure_ascii=False)

    print("=" * 80)
    print(f"实验: {arch_config.exp_name}")
    print(f"描述: {arch_config.description}")
    print("=" * 80)
    print(f"配置: {arch_config.to_dict()}")
    print("=" * 80)

    # 数据集
    train_dataset = HanfengDataset(cfg.data_root, cfg.train_mode, get_transforms('train', cfg.img_size))
    val_dataset = HanfengDataset(cfg.data_root, cfg.val_mode, get_transforms('val', cfg.img_size))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,
                           num_workers=cfg.num_workers, worker_init_fn=worker_init_fn)

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # 创建模型
    model = UNext_Architecture_Configurable(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        config=arch_config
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

    # 断点续训
    start_epoch = 0
    best_dice = 0.0
    if resume:
        checkpoint_path = os.path.join(save_dir, 'latest.pth')
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path,weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_dice = checkpoint['best_dice']
            print(f"从 epoch {start_epoch} 恢复训练, 最佳Dice: {best_dice:.4f}")

    # 训练历史
    history = {
        'train_loss': [], 'train_dice': [], 'train_iou': [],
        'val_loss': [], 'val_dice': [], 'val_iou': []
    }

    # 训练循环
    for epoch in range(start_epoch, cfg.num_epochs):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer,
                                       cfg.device, epoch, cfg, arch_config.exp_name)
        val_metrics = validate(model, val_loader, criterion, cfg.device, epoch,
                              cfg, arch_config.exp_name)
        scheduler.step()

        # 记录历史
        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['dice'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        history['val_iou'].append(val_metrics['iou'])

        # 打印结果
        print(f"\n[Train] Loss: {train_metrics['loss']:.4f} | Dice: {train_metrics['dice']:.4f} | IoU: {train_metrics['iou']:.4f}")
        print(f"[Val]   Loss: {val_metrics['loss']:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f}")

        # 保存最佳模型
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(model, optimizer, epoch, best_dice,
                          os.path.join(save_dir, 'best.pth'), arch_config)
            print(f"★ 保存最佳模型, Dice: {best_dice:.4f}")

        # 保存最新模型
        save_checkpoint(model, optimizer, epoch, best_dice,
                       os.path.join(save_dir, 'latest.pth'), arch_config)

        # 每10个epoch保存训练历史
        if (epoch + 1) % 10 == 0:
            history_path = os.path.join(log_dir, 'training_history.json')
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=4)

    # 保存最终训练历史
    history_path = os.path.join(log_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)

    # 保存最终结果摘要
    summary = {
        'exp_id': exp_id,
        'exp_name': arch_config.exp_name,
        'description': arch_config.description,
        'best_dice': best_dice,
        'final_train_dice': train_metrics['dice'],
        'final_val_dice': val_metrics['dice'],
        'total_epochs': cfg.num_epochs,
        'total_params': total_params,
    }

    summary_path = os.path.join(exp_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"{arch_config.exp_name} 训练完成!")
    print(f"最佳 Dice: {best_dice:.4f}")
    print(f"参数量: {total_params / 1e6:.2f}M")
    print(f"结果保存在: {exp_dir}")
    print(f"{'='*80}\n")

    return best_dice


def main():
    parser = argparse.ArgumentParser(description='架构组件消融实验 - 训练')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['all', 'single', 'custom'],
                       help='运行模式')
    parser.add_argument('--stage', type=int, choices=[5, 6, 7],
                       help='运行指定阶段 (5/6/7)')
    parser.add_argument('--exp_id', type=str,
                       help='单个实验ID (mode=single时使用)')
    parser.add_argument('--exp_list', type=str,
                       help='实验ID列表,逗号分隔 (mode=custom时使用)')
    parser.add_argument('--start_from', type=str,
                       help='从指定实验开始 (mode=all时使用)')
    parser.add_argument('--resume', action='store_true',
                       help='断点续训')

    args = parser.parse_args()

    cfg = AblationConfig()
    os.makedirs(cfg.ablation_root_dir, exist_ok=True)

    # 确定要运行的实验列表
    if args.mode == 'single':
        if not args.exp_id:
            print("错误: --mode single 需要指定 --exp_id")
            return
        exp_ids = [args.exp_id]

    elif args.mode == 'custom':
        if not args.exp_list:
            print("错误: --mode custom 需要指定 --exp_list")
            return
        exp_ids = [e.strip() for e in args.exp_list.split(',')]

    elif args.mode == 'all':
        if args.stage:
            # 运行指定阶段
            if args.stage == 5:
                manager = Stage5Manager()
            elif args.stage == 6:
                manager = Stage6Manager()
            else:  # stage == 7
                manager = Stage7Manager()
            all_exps = manager.get_all_configs()
            exp_ids = sorted(all_exps.keys())
            print(f"\n运行阶段{args.stage}的所有实验 ({len(exp_ids)}个)")
        else:
            # 运行所有实验
            manager = ArchitectureAblationManager()
            all_exps = manager.get_all_configs()
            exp_ids = sorted(all_exps.keys())
            print(f"\n运行所有实验 ({len(exp_ids)}个)")

        # 如果指定了起始实验
        if args.start_from and args.start_from in exp_ids:
            start_idx = exp_ids.index(args.start_from)
            exp_ids = exp_ids[start_idx:]
            print(f"从实验 {args.start_from} 开始运行")

    # 收集所有结果
    all_results = {}

    print("\n" + "=" * 80)
    print(f"开始运行 {len(exp_ids)} 个消融实验")
    print("=" * 80)

    for i, exp_id in enumerate(exp_ids, 1):
        print(f"\n>>> 进度: {i}/{len(exp_ids)} <<<\n")

        try:
            arch_config = get_architecture_config(exp_id)
            best_dice = train_single_experiment(exp_id, arch_config, cfg, resume=args.resume)

            all_results[exp_id] = {
                'exp_name': arch_config.exp_name,
                'description': arch_config.description,
                'best_dice': best_dice,
                'status': 'completed'
            }
        except Exception as e:
            print(f"\n错误: 实验 {exp_id} 失败: {str(e)}\n")
            import traceback
            traceback.print_exc()

            all_results[exp_id] = {
                'exp_name': exp_id,
                'description': 'Error',
                'best_dice': 0.0,
                'status': 'failed',
                'error': str(e)
            }

    # 保存总结果
    final_summary_path = os.path.join(cfg.ablation_root_dir, 'all_experiments_summary.json')
    with open(final_summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    # 打印最终汇总
    print("\n" + "=" * 80)
    print("所有消融实验完成!")
    print("=" * 80)
    print("\n实验结果汇总:")
    print(f"{'实验ID':<15} {'实验名称':<35} {'最佳Dice':<12} {'状态':<10}")
    print("-" * 80)
    for exp_id, result in all_results.items():
        status = result['status']
        dice = result['best_dice']
        name = result['exp_name']
        status_symbol = "✓" if status == 'completed' else "✗"
        print(f"{exp_id:<15} {name:<35} {dice:<12.4f} {status_symbol} {status}")

    print("\n" + "=" * 80)
    print(f"详细结果保存在: {final_summary_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
