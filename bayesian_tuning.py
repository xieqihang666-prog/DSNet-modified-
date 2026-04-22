"""
贝叶斯超参数调优脚本 (Optuna)
使用TPE (Tree-structured Parzen Estimator) 算法智能搜索最佳参数

特点：
- 智能采样：基于历史试验结果优化搜索方向
- 早停机制：节省计算资源
- 自动可视化：生成交互式HTML报告
- 参数重要性分析：找出关键参数

作者：基于Optuna框架
日期：2025-01
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import json
from datetime import datetime
from pathlib import Path
import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
    plot_contour
)
from models.UNeXt.Custom_Symmetric_UNet_Lightweight import CustomSymmetricUNetLightweight as UNext_Stripe
# from models.UNeXt.UNeXt_Stripe import UNext_Stripe
from utils.hanfeng_dataset import HanfengDataset
from utils.continuity_losses import StripeContinuityLoss
from metrics.metrics import cal_metric
from utils.drive_dataset import DriveDataset

from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    VerticalFlip, RandomBrightnessContrast, GaussNoise, Rotate
)
from albumentations.pytorch import ToTensorV2


# ==================== 配置 ====================

class BayesianConfig:
    """贝叶斯优化配置"""

    # 数据路径
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    train_mode = "train"
    val_mode = "testval"

    # 固定参数
    num_classes = 1
    input_channels = 3
    img_size = 224  # 固定图像尺寸
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0
    seed = 42

    # 训练配置
    max_epochs = 100          # 每次试验最大epoch
    early_stop_patience = 15  # 早停patience

    # Optuna配置
    n_trials = 100             # 总试验次数
    n_startup_trials = 10     # 随机探索的初始试验数

    # 保存路径
    save_dir = "./bayesian_results"
    study_name = f"unext_stripe_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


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


def get_transforms(mode='train', img_size=224, aug_params=None):
    """创建数据增强"""
    if aug_params is None:
        aug_params = {}

    if mode == 'train':
        return Compose([
            Resize(img_size, img_size),
            HorizontalFlip(p=aug_params.get('hflip_p', 0.5)),
            VerticalFlip(p=aug_params.get('vflip_p', 0.3)),
            Rotate(limit=aug_params.get('rotate_limit', 15),
                   p=aug_params.get('rotate_p', 0.3)),
            RandomBrightnessContrast(
                brightness_limit=aug_params.get('brightness_limit', 0.2),
                contrast_limit=aug_params.get('contrast_limit', 0.2),
                p=aug_params.get('bc_p', 0.3)
            ),
            GaussNoise(
                var_limit=(10, aug_params.get('noise_var_max', 30)),
                p=aug_params.get('noise_p', 0.2)
            ),
            Normalize(mean= [0.49740023, 0.27064886, 0.16243759],
                std=[0.12120488, 0.03610803, 0.01163430],
                     max_pixel_value=255.0),
            ToTensorV2()
        ])
    else:
        return Compose([
            Resize(img_size, img_size),
            Normalize( mean= [0.49740023, 0.27064886, 0.16243759],
                std=[0.12120488, 0.03610803, 0.01163430],
                     max_pixel_value=255.0),
            ToTensorV2()
        ])


def objective(trial, cfg):
    """
    Optuna目标函数

    参数:
        trial: Optuna trial对象
        cfg: 配置对象

    返回:
        float: 验证集最佳Dice分数
    """

    # ==================== 采样超参数 ====================

    # 基础训练参数
    batch_size = trial.suggest_categorical('batch_size', [2, 4, 8, 16])
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    img_size = 224  # 固定图像尺寸为224
    min_lr = trial.suggest_float('min_lr', 1e-8, 1e-5, log=True)

    # 损失函数权重（关键参数）
    loss_dice_weight = trial.suggest_float('loss_dice_weight', 0.1, 1.0)
    loss_topo_weight = trial.suggest_float('loss_topo_weight', 0.1, 1.0)
    loss_dir_weight = trial.suggest_float('loss_dir_weight', 0.1, 1.0)
    loss_direction = trial.suggest_categorical('loss_direction',
                                               ['vertical', 'horizontal', 'both'])

    # 数据增强参数
    aug_hflip_p = trial.suggest_float('aug_hflip_p', 0.0, 0.8)
    aug_vflip_p = trial.suggest_float('aug_vflip_p', 0.0, 0.8)
    aug_rotate_limit = trial.suggest_categorical('aug_rotate_limit', [10, 15, 20, 30])
    aug_rotate_p = trial.suggest_float('aug_rotate_p', 0.0, 0.8)
    aug_brightness_limit = trial.suggest_float('aug_brightness_limit', 0.1, 0.5)
    aug_contrast_limit = trial.suggest_float('aug_contrast_limit', 0.1, 0.5)
    aug_bc_p = trial.suggest_float('aug_bc_p', 0.0, 0.5)
    aug_noise_var_max = trial.suggest_categorical('aug_noise_var_max', [20, 30, 40, 50])
    aug_noise_p = trial.suggest_float('aug_noise_p', 0.0, 0.5)

    # 打印当前试验参数
    print(f"\n{'='*80}")
    print(f"Trial {trial.number} - 参数配置:")
    print(f"{'='*80}")
    print(f"  学习率: {learning_rate:.6f}")
    print(f"  批量大小: {batch_size}")
    print(f"  图像尺寸: {img_size} (固定)")
    print(f"  Dice权重: {loss_dice_weight:.3f}")
    print(f"  拓扑权重: {loss_topo_weight:.3f}")
    print(f"  方向权重: {loss_dir_weight:.3f}")
    print(f"  条纹方向: {loss_direction}")
    print(f"{'='*80}\n")

    # ==================== 准备数据 ====================

    worker_init_fn = seed_everything(cfg.seed)

    # 构建数据增强参数
    aug_params = {
        'hflip_p': aug_hflip_p,
        'vflip_p': aug_vflip_p,
        'rotate_limit': aug_rotate_limit,
        'rotate_p': aug_rotate_p,
        'brightness_limit': aug_brightness_limit,
        'contrast_limit': aug_contrast_limit,
        'bc_p': aug_bc_p,
        'noise_var_max': aug_noise_var_max,
        'noise_p': aug_noise_p,
    }

    # 数据集
    # train_dataset = HanfengDataset(
    #     cfg.data_root, cfg.train_mode,
    #     get_transforms('train', img_size, aug_params)
    # )
    # val_dataset = HanfengDataset(
    #     cfg.data_root, cfg.val_mode,
    #     get_transforms('val', img_size)
    # )
    train_dataset = DriveDataset(img_dir="D:\\Data\\DRIVE",
                            mask_dir='D:\\Data\\DRIVE',img_ext='.tif',mask_ext='_manual1.gif',transform=get_transforms('train', cfg.img_size),mode='training')
    val_dataset = DriveDataset(img_dir="D:\\Data\\DRIVE",
                            mask_dir='D:\\Data\\DRIVE',img_ext='.tif',mask_ext='_manual1.gif',transform=get_transforms('val', cfg.img_size),mode='test')
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=cfg.num_workers, worker_init_fn=worker_init_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=cfg.num_workers, worker_init_fn=worker_init_fn
    )

    # ==================== 构建模型 ====================

    model = UNext_Stripe(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels
    ).to(cfg.device)

    # 损失函数
    criterion = StripeContinuityLoss(
        use_bce=True,
        use_dice=True,
        use_topo=True,
        use_dir=True,
        use_conn=False,
        bce_weight=1.0,
        dice_weight=loss_dice_weight,
        topo_weight=loss_topo_weight,
        dir_weight=loss_dir_weight,
        direction=loss_direction
    ).to(cfg.device)

    # 优化器
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # 学习率调度器
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.max_epochs,
        eta_min=min_lr
    )

    # ==================== 训练循环 ====================

    best_dice = 0.0
    epochs_without_improvement = 0

    for epoch in range(cfg.max_epochs):
        # 训练
        model.train()
        train_losses = []

        for images, masks, meta in train_loader:
            images = images.to(cfg.device)
            masks = masks.to(cfg.device).permute(0, 3, 1, 2)

            outputs = model(images)
            loss, _ = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # 验证
        model.eval()
        val_losses, val_dices = [], []

        with torch.no_grad():
            for images, masks, meta in val_loader:
                images = images.to(cfg.device)
                masks = masks.to(cfg.device).permute(0, 3, 1, 2)

                outputs = model(images)
                loss, _ = criterion(outputs, masks)

                _, dice, _ = cal_metric(outputs, masks)
                val_losses.append(loss.item())
                val_dices.append(dice)

        scheduler.step()

        # 计算指标
        epoch_train_loss = np.mean(train_losses)
        epoch_val_loss = np.mean(val_losses)
        epoch_val_dice = np.mean(val_dices)

        # 打印进度
        print(f"Epoch {epoch+1}/{cfg.max_epochs} - "
              f"Train Loss: {epoch_train_loss:.4f}, "
              f"Val Loss: {epoch_val_loss:.4f}, "
              f"Val Dice: {epoch_val_dice:.4f}")

        # Optuna剪枝（提前停止不promising的试验）
        trial.report(epoch_val_dice, epoch)
        if trial.should_prune():
            print(f"Trial {trial.number} 被剪枝于 epoch {epoch+1}")
            raise optuna.TrialPruned()

        # 早停
        if epoch_val_dice > best_dice:
            best_dice = epoch_val_dice
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cfg.early_stop_patience:
            print(f"早停于 epoch {epoch+1}, 最佳 Dice: {best_dice:.4f}")
            break

    # 清理内存
    del model, criterion, optimizer, scheduler
    torch.cuda.empty_cache()

    return best_dice


def run_bayesian_optimization(cfg):
    """运行贝叶斯优化"""

    print("=" * 80)
    print("贝叶斯超参数优化 (Optuna TPE)")
    print("=" * 80)
    print(f"总试验次数: {cfg.n_trials}")
    print(f"每次试验最大epoch: {cfg.max_epochs}")
    print(f"早停patience: {cfg.early_stop_patience}")
    print(f"图像尺寸: {cfg.img_size} (固定)")
    print(f"使用设备: {cfg.device}")
    print(f"结果保存到: {cfg.save_dir}")
    print("=" * 80 + "\n")

    # 创建保存目录
    os.makedirs(cfg.save_dir, exist_ok=True)

    # 创建Optuna study
    study = optuna.create_study(
        study_name=cfg.study_name,
        direction='maximize',  # 最大化Dice分数
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=cfg.n_startup_trials,  # 前N次随机探索
            seed=cfg.seed
        ),
        pruner=optuna.pruners.MedianPruner(  # 剪枝不promising的试验
            n_startup_trials=5,
            n_warmup_steps=10
        )
    )

    # 运行优化
    study.optimize(
        lambda trial: objective(trial, cfg),
        n_trials=cfg.n_trials,
        show_progress_bar=True,
        catch=(Exception,)  # 捕获异常继续运行
    )

    # ==================== 保存结果 ====================

    print("\n" + "=" * 80)
    print("优化完成!")
    print("=" * 80)

    # 最佳参数
    best_params = study.best_params
    best_value = study.best_value

    print(f"\n最佳 Dice 分数: {best_value:.4f}")
    print(f"\n最佳参数:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")

    # 保存最佳参数为JSON
    result_dict = {
        'best_score': best_value,
        'best_params': best_params,
        'n_trials': len(study.trials),
        'study_name': cfg.study_name,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    json_path = os.path.join(cfg.save_dir, f'{cfg.study_name}_best_params.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=4, ensure_ascii=False)
    print(f"\n最佳参数已保存到: {json_path}")

    # 保存完整试验历史
    trials_data = []
    for trial in study.trials:
        if trial.value is not None:
            trials_data.append({
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'state': str(trial.state)
            })

    history_path = os.path.join(cfg.save_dir, f'{cfg.study_name}_all_trials.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(trials_data, f, indent=4)
    print(f"完整试验历史已保存到: {history_path}")

    # ==================== 生成可视化报告 ====================

    print("\n生成可视化报告...")

    try:
        # 1. 优化历史
        fig = plot_optimization_history(study)
        fig.write_html(os.path.join(cfg.save_dir, f'{cfg.study_name}_history.html'))
        print(f"  ✓ 优化历史: {cfg.study_name}_history.html")

        # 2. 参数重要性
        fig = plot_param_importances(study)
        fig.write_html(os.path.join(cfg.save_dir, f'{cfg.study_name}_importance.html'))
        print(f"  ✓ 参数重要性: {cfg.study_name}_importance.html")

        # 3. 参数切片图
        fig = plot_slice(study)
        fig.write_html(os.path.join(cfg.save_dir, f'{cfg.study_name}_slice.html'))
        print(f"  ✓ 参数切片: {cfg.study_name}_slice.html")

        # 4. 参数等高线图（最重要的参数对）
        important_params = [
            'learning_rate', 'loss_topo_weight',
            'loss_dir_weight', 'batch_size'
        ]

        # 只绘制存在的参数组合
        param_pairs = []
        for i in range(len(important_params)):
            for j in range(i+1, len(important_params)):
                if (important_params[i] in best_params and
                    important_params[j] in best_params):
                    param_pairs.append([important_params[i], important_params[j]])

        if param_pairs:
            fig = plot_contour(study, params=param_pairs[0])
            fig.write_html(os.path.join(cfg.save_dir, f'{cfg.study_name}_contour.html'))
            print(f"  ✓ 参数等高线: {cfg.study_name}_contour.html")

    except Exception as e:
        print(f"  ⚠ 可视化生成部分失败: {str(e)}")

    # ==================== 生成文本报告 ====================

    report_path = os.path.join(cfg.save_dir, f'{cfg.study_name}_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("贝叶斯优化报告\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Study名称: {cfg.study_name}\n")
        f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总试验次数: {len(study.trials)}\n")
        f.write(f"完成试验数: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}\n")
        f.write(f"剪枝试验数: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}\n\n")

        f.write("=" * 80 + "\n")
        f.write("最佳结果\n")
        f.write("=" * 80 + "\n")
        f.write(f"Dice分数: {best_value:.4f}\n\n")

        f.write("最佳参数:\n")
        for key, value in best_params.items():
            f.write(f"  {key}: {value}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("Top 10 试验\n")
        f.write("=" * 80 + "\n")

        completed_trials = [t for t in study.trials if t.value is not None]
        top_trials = sorted(completed_trials, key=lambda t: t.value, reverse=True)[:10]

        for i, trial in enumerate(top_trials, 1):
            f.write(f"\n{i}. Trial {trial.number} - Dice: {trial.value:.4f}\n")
            f.write(f"   学习率: {trial.params.get('learning_rate', 'N/A'):.6f}\n")
            f.write(f"   批量大小: {trial.params.get('batch_size', 'N/A')}\n")
            f.write(f"   拓扑权重: {trial.params.get('loss_topo_weight', 'N/A'):.3f}\n")
            f.write(f"   方向权重: {trial.params.get('loss_dir_weight', 'N/A'):.3f}\n")

    print(f"\n文本报告已保存到: {report_path}")

    print("\n" + "=" * 80)
    print("所有结果已保存!")
    print("=" * 80)

    return study


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='贝叶斯超参数优化')
    parser.add_argument('--n_trials', type=int, default=50,
                       help='试验总次数 (默认: 50)')
    parser.add_argument('--max_epochs', type=int, default=100,
                       help='每次试验最大epoch (默认: 100)')
    parser.add_argument('--early_stop', type=int, default=15,
                       help='早停patience (默认: 15)')
    parser.add_argument('--n_startup', type=int, default=10,
                       help='随机探索的初始试验数 (默认: 10)')

    args = parser.parse_args()

    # 创建配置
    cfg = BayesianConfig()
    cfg.n_trials = args.n_trials
    cfg.max_epochs = args.max_epochs
    cfg.early_stop_patience = args.early_stop
    cfg.n_startup_trials = args.n_startup

    # 运行优化
    study = run_bayesian_optimization(cfg)

    print("\n提示:")
    print("1. 使用最佳参数训练完整模型:")
    print(f"   python train_with_best_params.py --params_file {cfg.save_dir}/{cfg.study_name}_best_params.json")
    print("\n2. 查看可视化报告:")
    print(f"   打开 {cfg.save_dir}/{cfg.study_name}_*.html")
    print("\n3. 分析所有结果:")
    print(f"   python analyze_results.py --results_dir {cfg.save_dir}")


if __name__ == '__main__':
    main()
