"""
边缘增强解码器消融实验测试脚本 (阶段3)

用于测试已训练好的消融实验模型

使用方法:
    # 测试单个实验
    python test_ablation_exp3.py --exp exp3.1

    # 测试所有实验
    python test_ablation_exp3.py --all

    # 生成可视化结果
    python test_ablation_exp3.py --exp exp3.1 --visualize --num_samples 10
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import argparse
import json
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import cv2

# 导入模型和工具
from models.UNeXt.UNeXt_Stripe_MultiScale import UNext_Stripe_MultiScale
from models.UNeXt.EdgeDecoder_Ablation import get_edge_decoder
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


# ==================== 配置 ====================

class TestConfig:
    """测试配置"""
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"  # 或者 "test"
    img_size = 224
    batch_size = 8
    num_workers = 0
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 实验配置
    checkpoint_base_dir = "./checkpoints/ablation_exp3"
    results_dir = "./results/ablation_exp3"
    visualization_dir = "./visualizations/ablation_exp3"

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

def get_test_transforms(img_size=224):
    """获取测试数据transforms"""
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
    model = UNext_Stripe_MultiScale(
        num_classes=1,
        input_channels=3,
        embed_dims=[16, 32, 128, 160, 256],
        img_size=cfg.img_size
    )

    # 替换decoder5
    model.decoder5 = get_edge_decoder(exp_name, in_channels=16, out_channels=16)

    return model


def load_model(exp_name, checkpoint_path, cfg):
    """加载训练好的模型"""
    model = create_model_with_decoder(exp_name, cfg)
    model = model.to(cfg.device)

    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"✓ 模型加载成功: {checkpoint_path}")
    if 'epoch' in checkpoint:
        print(f"  训练轮数: {checkpoint['epoch']}")
    if 'best_dice' in checkpoint:
        print(f"  最佳Dice: {checkpoint['best_dice']:.4f}")

    return model


# ==================== 测试函数 ====================

@torch.no_grad()
def test_model(model, dataloader, device, return_predictions=False):
    """测试模型性能"""
    model.eval()

    ious, dices, f1s = [], [], []
    all_predictions = [] if return_predictions else None
    all_masks = [] if return_predictions else None

    pbar = tqdm(dataloader, desc='Testing')
    for images, masks, meta in pbar:
        images = images.to(device)
        masks = masks.to(device).permute(0, 3, 1, 2)

        # 推理
        outputs = model(images)

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        # 保存预测结果（用于可视化）
        if return_predictions:
            preds = torch.sigmoid(outputs) > 0.5
            all_predictions.append(preds.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

        pbar.set_postfix({
            'Dice': f'{dice:.4f}',
            'IoU': f'{iou:.4f}',
            'F1': f'{f1:.4f}'
        })

    # 计算统计结果
    results = {
        'iou_mean': np.mean(ious),
        'iou_std': np.std(ious),
        'iou_min': np.min(ious),
        'iou_max': np.max(ious),
        'dice_mean': np.mean(dices),
        'dice_std': np.std(dices),
        'dice_min': np.min(dices),
        'dice_max': np.max(dices),
        'f1_mean': np.mean(f1s),
        'f1_std': np.std(f1s),
        'f1_min': np.min(f1s),
        'f1_max': np.max(f1s),
        'num_samples': len(ious)
    }

    if return_predictions:
        results['predictions'] = np.concatenate(all_predictions, axis=0)
        results['masks'] = np.concatenate(all_masks, axis=0)

    return results


# ==================== 可视化函数 ====================

def visualize_predictions(images, masks, predictions, exp_name, save_dir, num_samples=5):
    """可视化预测结果"""
    os.makedirs(save_dir, exist_ok=True)

    num_samples = min(num_samples, len(images))

    for i in range(num_samples):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 原图
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = (img - img.min()) / (img.max() - img.min())
        axes[0].imshow(img)
        axes[0].set_title('Input Image')
        axes[0].axis('off')

        # Ground Truth
        mask = masks[i, 0].cpu().numpy()
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')

        # 预测结果
        pred = predictions[i, 0]
        axes[2].imshow(pred, cmap='gray')
        axes[2].set_title(f'Prediction ({exp_name})')
        axes[2].axis('off')

        plt.tight_layout()
        save_path = os.path.join(save_dir, f'{exp_name}_sample_{i+1}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"✓ 可视化结果已保存至: {save_dir}")


def visualize_comparison(all_results, save_dir):
    """可视化所有实验的对比"""
    os.makedirs(save_dir, exist_ok=True)

    # 提取数据
    exp_names = [r['exp_name'] for r in all_results]
    dice_means = [r['dice_mean'] for r in all_results]
    dice_stds = [r['dice_std'] for r in all_results]
    iou_means = [r['iou_mean'] for r in all_results]
    f1_means = [r['f1_mean'] for r in all_results]

    # 绘图1: Dice对比（带误差棒）
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(exp_names))
    ax.bar(x, dice_means, yerr=dice_stds, capsize=5, alpha=0.7, color='skyblue')
    ax.set_xlabel('Experiment', fontsize=12)
    ax.set_ylabel('Dice Score', fontsize=12)
    ax.set_title('Dice Score Comparison Across Experiments', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'dice_comparison.png'), dpi=300)
    plt.close()

    # 绘图2: 多指标对比
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(exp_names))
    width = 0.25

    ax.bar(x - width, dice_means, width, label='Dice', alpha=0.8, color='skyblue')
    ax.bar(x, iou_means, width, label='IoU', alpha=0.8, color='lightcoral')
    ax.bar(x + width, f1_means, width, label='F1', alpha=0.8, color='lightgreen')

    ax.set_xlabel('Experiment', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Multi-Metric Comparison Across Experiments', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'multi_metric_comparison.png'), dpi=300)
    plt.close()

    print(f"✓ 对比图表已保存至: {save_dir}")


# ==================== 单个实验测试 ====================

def test_single_experiment(exp_name, exp_desc, cfg, visualize=False, num_vis_samples=5):
    """测试单个实验"""

    print(f"\n{'='*80}")
    print(f"测试实验: {exp_name} - {exp_desc}")
    print(f"{'='*80}\n")

    # 检查checkpoint是否存在
    checkpoint_dir = os.path.join(cfg.checkpoint_base_dir, exp_name)
    checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')

    if not os.path.exists(checkpoint_path):
        print(f"❌ 未找到checkpoint: {checkpoint_path}")
        return None

    # 创建数据集
    print("加载测试数据集...")
    test_dataset = HanfengDataset(
        cfg.data_root,
        mode=cfg.test_mode,
        transform=get_test_transforms(cfg.img_size)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True
    )

    print(f"测试集: {len(test_dataset)} 样本")

    # 加载模型
    print(f"\n加载模型...")
    model = load_model(exp_name, checkpoint_path, cfg)

    # 测试模型
    print(f"\n开始测试...")
    results = test_model(model, test_loader, cfg.device, return_predictions=visualize)

    # 打印结果
    print(f"\n{'='*60}")
    print(f"测试结果 ({exp_name}):")
    print(f"{'='*60}")
    print(f"Dice:  {results['dice_mean']:.4f} ± {results['dice_std']:.4f}  "
          f"[{results['dice_min']:.4f}, {results['dice_max']:.4f}]")
    print(f"IoU:   {results['iou_mean']:.4f} ± {results['iou_std']:.4f}  "
          f"[{results['iou_min']:.4f}, {results['iou_max']:.4f}]")
    print(f"F1:    {results['f1_mean']:.4f} ± {results['f1_std']:.4f}  "
          f"[{results['f1_min']:.4f}, {results['f1_max']:.4f}]")
    print(f"{'='*60}\n")

    # 可视化
    if visualize and 'predictions' in results:
        vis_dir = os.path.join(cfg.visualization_dir, exp_name)
        # 从数据加载器获取原始图像
        images_list = []
        for i, (images, masks, _) in enumerate(test_loader):
            images_list.append(images)
            if len(images_list) * cfg.batch_size >= num_vis_samples:
                break

        images_tensor = torch.cat(images_list, dim=0)[:num_vis_samples]
        masks_tensor = torch.from_numpy(results['masks'][:num_vis_samples])
        preds_tensor = results['predictions'][:num_vis_samples]

        visualize_predictions(
            images_tensor,
            masks_tensor,
            preds_tensor,
            exp_name,
            vis_dir,
            num_vis_samples
        )

    # 保存结果
    results_summary = {
        'exp_name': exp_name,
        'exp_desc': exp_desc,
        'dice_mean': float(results['dice_mean']),
        'dice_std': float(results['dice_std']),
        'dice_min': float(results['dice_min']),
        'dice_max': float(results['dice_max']),
        'iou_mean': float(results['iou_mean']),
        'iou_std': float(results['iou_std']),
        'iou_min': float(results['iou_min']),
        'iou_max': float(results['iou_max']),
        'f1_mean': float(results['f1_mean']),
        'f1_std': float(results['f1_std']),
        'f1_min': float(results['f1_min']),
        'f1_max': float(results['f1_max']),
        'num_samples': results['num_samples']
    }

    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results_summary


# ==================== 批量测试 ====================

def test_all_experiments(cfg, visualize=False, num_vis_samples=5):
    """批量测试所有实验"""

    print(f"\n{'='*80}")
    print(f"批量测试消融实验 (阶段3)")
    print(f"{'='*80}")
    print(f"设备: {cfg.device}")
    print(f"实验数量: {len(cfg.experiments)}")
    print(f"{'='*80}\n")

    # 创建结果目录
    os.makedirs(cfg.results_dir, exist_ok=True)

    all_results = []

    # 依次测试每个实验
    for exp_name, exp_desc in cfg.experiments:
        try:
            results = test_single_experiment(
                exp_name, exp_desc, cfg,
                visualize=visualize,
                num_vis_samples=num_vis_samples
            )

            if results is not None:
                all_results.append(results)

        except Exception as e:
            print(f"\n❌ 测试 {exp_name} 失败: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # 生成汇总报告
    if len(all_results) > 0:
        print(f"\n{'='*80}")
        print(f"生成测试汇总报告...")
        print(f"{'='*80}\n")

        # 创建结果表格
        results_df = pd.DataFrame(all_results)

        # 按Dice排序
        results_df = results_df.sort_values('dice_mean', ascending=False)

        # 保存CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = os.path.join(cfg.results_dir, f'test_results_{timestamp}.csv')
        results_df.to_csv(csv_path, index=False)

        # 打印汇总表格
        print("\n" + "="*100)
        print("测试结果汇总")
        print("="*100)
        print(f"{'实验编号':<10} {'描述':<35} {'Dice':<20} {'IoU':<20}")
        print("-"*100)

        for _, row in results_df.iterrows():
            print(f"{row['exp_name']:<10} {row['exp_desc']:<35} "
                  f"{row['dice_mean']:.4f}±{row['dice_std']:.4f}     "
                  f"{row['iou_mean']:.4f}±{row['iou_std']:.4f}")

        print("="*100)

        # 最佳配置
        best_exp = results_df.iloc[0]
        print(f"\n最佳配置: {best_exp['exp_name']} - {best_exp['exp_desc']}")
        print(f"Dice: {best_exp['dice_mean']:.4f} ± {best_exp['dice_std']:.4f}")

        # 保存JSON
        summary = {
            'timestamp': timestamp,
            'test_mode': cfg.test_mode,
            'best_experiment': {
                'name': best_exp['exp_name'],
                'description': best_exp['exp_desc'],
                'dice_mean': float(best_exp['dice_mean']),
                'dice_std': float(best_exp['dice_std']),
                'iou_mean': float(best_exp['iou_mean'])
            },
            'all_results': all_results
        }

        json_path = os.path.join(cfg.results_dir, f'test_summary_{timestamp}.json')
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"\n结果已保存:")
        print(f"- CSV: {csv_path}")
        print(f"- JSON: {json_path}")

        # 生成对比图表
        if visualize:
            print(f"\n生成对比图表...")
            visualize_comparison(all_results, cfg.visualization_dir)

        print(f"\n{'='*80}\n")

        return results_df

    else:
        print("\n❌ 没有成功测试的实验")
        return None


# ==================== 主函数 ====================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='测试边缘增强解码器消融实验')

    parser.add_argument('--exp', type=str, default=None,
                       help='实验名称 (例如: exp3.1)')
    parser.add_argument('--all', action='store_true',
                       help='测试所有实验')
    parser.add_argument('--visualize', action='store_true',
                       help='生成可视化结果')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='可视化样本数量')

    args = parser.parse_args()
    cfg = TestConfig()

    if args.all:
        # 测试所有实验
        test_all_experiments(cfg, visualize=args.visualize, num_vis_samples=args.num_samples)

    elif args.exp:
        # 测试单个实验
        exp_name = args.exp.lower()
        exp_desc = None

        # 查找实验描述
        for name, desc in cfg.experiments:
            if name == exp_name:
                exp_desc = desc
                break

        if exp_desc is None:
            print(f"❌ 未知实验: {exp_name}")
            print(f"可用实验: {[name for name, _ in cfg.experiments]}")
            return

        test_single_experiment(
            exp_name, exp_desc, cfg,
            visualize=args.visualize,
            num_vis_samples=args.num_samples
        )

    else:
        print("请指定 --exp 或 --all")
        parser.print_help()


if __name__ == "__main__":
    main()
