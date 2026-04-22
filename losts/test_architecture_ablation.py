"""
架构组件消融实验 - 自动化测试脚本

使用方法：
1. 测试所有实验: python test_architecture_ablation.py --mode all
2. 按阶段测试: python test_architecture_ablation.py --stage 5 --mode all
3. 测试单个实验: python test_architecture_ablation.py --mode single --exp_id exp_5_1
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import argparse
import json
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2

from models.UNeXt.UNeXt_Architecture_Configurable import UNext_Architecture_Configurable
from ablation_configs.architecture_configs import (
    get_architecture_config,
    Stage5Manager, Stage6Manager, Stage7Manager,
    ArchitectureAblationManager
)

from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    """测试配置"""
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"

    num_classes = 1
    input_channels = 3
    batch_size = 8
    img_size = 224

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 0

    ablation_root_dir = "./ablation_results/architecture"
    save_visualizations = True
    num_vis_samples = 10


def get_test_transforms(img_size=224):
    """测试数据预处理"""
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
        ToTensorV2()
    ])


@torch.no_grad()
def test_model(model, dataloader, device, exp_name, save_vis=False, vis_dir=None, num_vis=10):
    """测试模型"""
    model.eval()

    ious, dices, f1s = [], [], []
    precisions, recalls = [], []

    vis_count = 0

    pbar = tqdm(dataloader, desc=f'[{exp_name}] Testing')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        outputs = model(images)

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        # 计算precision和recall
        pred_binary = (torch.sigmoid(outputs) > 0.5).float()
        true_positive = (pred_binary * masks).sum().item()
        false_positive = (pred_binary * (1 - masks)).sum().item()
        false_negative = ((1 - pred_binary) * masks).sum().item()

        precision = true_positive / (true_positive + false_positive + 1e-8)
        recall = true_positive / (true_positive + false_negative + 1e-8)
        precisions.append(precision)
        recalls.append(recall)

        pbar.set_postfix({'Dice': f'{dice:.4f}', 'IoU': f'{iou:.4f}', 'F1': f'{f1:.4f}'})

        # 保存可视化
        if save_vis and vis_dir and vis_count < num_vis:
            for i in range(images.shape[0]):
                if vis_count >= num_vis:
                    break

                pred_mask = torch.sigmoid(outputs[i, 0]).cpu().numpy()
                pred_binary_np = (pred_mask > 0.5).astype(np.uint8) * 255

                img_name = f"sample_{vis_count:03d}.png"
                cv2.imwrite(os.path.join(vis_dir, f"pred_{img_name}"), pred_binary_np)

                true_mask = masks[i, 0].cpu().numpy()
                true_binary_np = (true_mask > 0.5).astype(np.uint8) * 255
                cv2.imwrite(os.path.join(vis_dir, f"true_{img_name}"), true_binary_np)

                comparison = np.hstack([true_binary_np, pred_binary_np])
                cv2.imwrite(os.path.join(vis_dir, f"comparison_{img_name}"), comparison)

                vis_count += 1

    metrics = {
        'iou': float(np.mean(ious)),
        'dice': float(np.mean(dices)),
        'f1': float(np.mean(f1s)),
        'precision': float(np.mean(precisions)),
        'recall': float(np.mean(recalls)),
        'iou_std': float(np.std(ious)),
        'dice_std': float(np.std(dices)),
        'f1_std': float(np.std(f1s)),
    }

    return metrics


def test_single_experiment(exp_id, arch_config, cfg):
    """测试单个消融实验"""

    exp_dir = os.path.join(cfg.ablation_root_dir, arch_config.exp_name)
    checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    if not os.path.exists(checkpoint_path):
        print(f"警告: 未找到checkpoint: {checkpoint_path}")
        return None

    print("=" * 80)
    print(f"测试实验: {arch_config.exp_name}")
    print(f"描述: {arch_config.description}")
    print("=" * 80)

    # 数据集
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    print(f"测试集大小: {len(test_dataset)}")

    # 创建模型
    model = UNext_Architecture_Configurable(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        config=arch_config
    ).to(cfg.device)

    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载checkpoint: epoch {checkpoint['epoch']}, 训练最佳Dice: {checkpoint['best_dice']:.4f}")

    # 创建可视化目录
    vis_dir = None
    if cfg.save_visualizations:
        vis_dir = os.path.join(exp_dir, "visualizations")
        os.makedirs(vis_dir, exist_ok=True)

    # 测试
    metrics = test_model(model, test_loader, cfg.device, arch_config.exp_name,
                        save_vis=cfg.save_visualizations, vis_dir=vis_dir,
                        num_vis=cfg.num_vis_samples)

    # 保存测试结果
    test_results = {
        'exp_id': exp_id,
        'exp_name': arch_config.exp_name,
        'description': arch_config.description,
        'arch_config': arch_config.to_dict(),
        'test_mode': cfg.test_mode,
        'metrics': metrics,
        'checkpoint_epoch': checkpoint['epoch'],
        'train_best_dice': float(checkpoint['best_dice']),
        'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    results_path = os.path.join(exp_dir, f'test_results_{cfg.test_mode}.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=4, ensure_ascii=False)

    # 打印结果
    print("\n测试结果:")
    print(f"  IoU:       {metrics['iou']:.4f} ± {metrics['iou_std']:.4f}")
    print(f"  Dice:      {metrics['dice']:.4f} ± {metrics['dice_std']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f} ± {metrics['f1_std']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"\n结果保存在: {results_path}")
    print("=" * 80 + "\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description='架构组件消融实验 - 测试')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['all', 'single', 'custom'],
                       help='测试模式')
    parser.add_argument('--stage', type=int, choices=[5, 6, 7],
                       help='测试指定阶段')
    parser.add_argument('--exp_id', type=str,
                       help='单个实验ID')
    parser.add_argument('--exp_list', type=str,
                       help='实验ID列表,逗号分隔')
    parser.add_argument('--test_mode', type=str, default='testval',
                       choices=['testval', 'test'],
                       help='测试数据集模式')
    parser.add_argument('--no_vis', action='store_true',
                       help='不保存可视化结果')

    args = parser.parse_args()

    cfg = TestConfig()
    cfg.test_mode = args.test_mode
    if args.no_vis:
        cfg.save_visualizations = False

    # 确定要测试的实验列表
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
            if args.stage == 5:
                manager = Stage5Manager()
            elif args.stage == 6:
                manager = Stage6Manager()
            else:
                manager = Stage7Manager()
            all_exps = manager.get_all_configs()
            exp_ids = sorted(all_exps.keys())
        else:
            manager = ArchitectureAblationManager()
            all_exps = manager.get_all_configs()
            exp_ids = sorted(all_exps.keys())

    all_results = {}

    print("\n" + "=" * 80)
    print(f"开始测试 {len(exp_ids)} 个消融实验")
    print(f"测试集: {cfg.test_mode}")
    print("=" * 80)

    for i, exp_id in enumerate(exp_ids, 1):
        print(f"\n>>> 进度: {i}/{len(exp_ids)} <<<\n")

        try:
            arch_config = get_architecture_config(exp_id)
            metrics = test_single_experiment(exp_id, arch_config, cfg)

            if metrics:
                all_results[exp_id] = {
                    'exp_name': arch_config.exp_name,
                    'description': arch_config.description,
                    'metrics': metrics,
                    'status': 'completed'
                }
            else:
                all_results[exp_id] = {
                    'exp_name': arch_config.exp_name,
                    'description': arch_config.description,
                    'status': 'no_checkpoint'
                }
        except Exception as e:
            print(f"\n错误: 测试 {exp_id} 失败: {str(e)}\n")
            all_results[exp_id] = {
                'exp_name': exp_id,
                'description': 'Error',
                'status': 'failed',
                'error': str(e)
            }

    # 保存汇总结果
    summary_path = os.path.join(cfg.ablation_root_dir, f'test_summary_{cfg.test_mode}.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    # 打印对比表格
    print("\n" + "=" * 80)
    print("所有实验测试完成!")
    print("=" * 80)
    print("\n测试结果汇总:")
    print(f"{'实验ID':<15} {'Dice':<10} {'IoU':<10} {'F1':<10} {'Precision':<12} {'Recall':<10}")
    print("-" * 80)

    for exp_id, result in all_results.items():
        if result['status'] == 'completed':
            m = result['metrics']
            print(f"{exp_id:<15} {m['dice']:<10.4f} {m['iou']:<10.4f} {m['f1']:<10.4f} {m['precision']:<12.4f} {m['recall']:<10.4f}")
        else:
            print(f"{exp_id:<15} {result['status']:<50}")

    print("\n" + "=" * 80)
    print(f"详细结果保存在: {summary_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
