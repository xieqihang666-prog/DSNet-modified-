"""
UNetFormer_LWGANet_L2 测试脚本
测试训练好的 LWGANet 模型在测试集上的性能
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2

# 添加 LWGANet 项目路径
sys.path.insert(0, r"D:\github\LWGANet-main\segmentation")

# 导入模型
from models.LWGANet.UNetFormer_lwganet import UNetFormer_LWGANet_L2

# 导入数据集和工具
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

# 数据预处理
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    """测试配置"""
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"  # 测试集模式

    # 模型参数（与训练时保持一致）
    num_classes = 1
    input_channels = 3
    decode_channels = 64
    dropout = 0.1
    window_size = 8
    img_size = 224

    # 测试参数
    model_path = "./checkpoints/lwganet_l2/best.pth"  # 最佳模型路径
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    num_workers = 0

    # 保存设置
    save_dir = "./results/lwganet_l2"
    save_predictions = True  # 是否保存预测结果
    save_comparisons = True  # 是否保存对比图


def get_test_transforms(img_size=224):
    """
    测试数据预处理（不包含数据增强）
    """
    return Compose([
        Resize(img_size, img_size),
        Normalize(
            mean=[0.105, 0.105, 0.105],
            std=[0.203, 0.203, 0.203],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def load_model(cfg):
    """
    加载训练好的模型

    Args:
        cfg: 配置对象

    Returns:
        model: 加载权重后的模型
    """
    # 创建模型
    model = UNetFormer_LWGANet_L2(
        num_classes=cfg.num_classes,
        decode_channels=cfg.decode_channels,
        dropout=cfg.dropout,
        window_size=cfg.window_size
    ).to(cfg.device)

    # 加载检查点
    checkpoint = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 提取训练信息
    epoch = checkpoint.get('epoch', 'unknown')
    best_dice = checkpoint.get('best_dice', 0.0)

    print(f"✓ 加载模型: {cfg.model_path}")
    print(f"  训练轮数: {epoch}")
    print(f"  最佳 Dice: {best_dice:.4f}")

    return model


def save_prediction(images, masks, outputs, meta, batch_idx, cfg):
    """
    保存预测结果和对比图

    Args:
        images: 输入图像
        masks: 真值掩码
        outputs: 模型输出（可能是元组）
        meta: 元数据
        batch_idx: 批次索引
        cfg: 配置对象
    """
    # 提取主输出
    if isinstance(outputs, (list, tuple)):
        main_output = outputs[0]
    else:
        main_output = outputs

    # 转换为概率
    pred = torch.sigmoid(main_output)
    pred_binary = (pred > 0.5).float()

    for i in range(images.shape[0]):
        # ===== 反归一化图像 =====
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = img * np.array([0.203, 0.203, 0.203]) + np.array([0.105, 0.105, 0.105])
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

        # ===== 转换掩码和预测 =====
        mask = masks[i, 0].cpu().numpy()
        pred_np = pred_binary[i, 0].cpu().numpy()

        # ===== 获取文件名 =====
        if 'filename' in meta:
            filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
        else:
            filename = f'sample_{batch_idx * cfg.batch_size + i}'
        filename = os.path.splitext(filename)[0]

        # ===== 保存预测掩码 =====
        if cfg.save_predictions:
            pred_path = os.path.join(cfg.save_dir, 'predictions', f'{filename}_pred.png')
            os.makedirs(os.path.dirname(pred_path), exist_ok=True)
            cv2.imwrite(pred_path, (pred_np * 255).astype(np.uint8))

        # ===== 保存对比图 =====
        if cfg.save_comparisons:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            # 输入图像
            axes[0].imshow(img)
            axes[0].set_title('Input Image')
            axes[0].axis('off')

            # Ground Truth
            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')

            # 预测结果
            axes[2].imshow(pred_np, cmap='gray')
            axes[2].set_title('Prediction (LWGANet-L2)')
            axes[2].axis('off')

            # Overlay 对比图
            overlay = img.copy()
            overlay[mask > 0.5] = [0, 255, 0]          # GT: 绿色
            overlay[pred_np > 0.5] = [255, 0, 0]       # Pred: 红色
            overlay[(mask > 0.5) & (pred_np > 0.5)] = [255, 255, 0]  # 重叠: 黄色
            axes[3].imshow(overlay)
            axes[3].set_title('Overlay (GT:Green, Pred:Red, Overlap:Yellow)')
            axes[3].axis('off')

            plt.tight_layout()
            comp_path = os.path.join(cfg.save_dir, 'comparisons', f'{filename}_compare.png')
            os.makedirs(os.path.dirname(comp_path), exist_ok=True)
            plt.savefig(comp_path, dpi=100, bbox_inches='tight')
            plt.close()


@torch.no_grad()
def test(cfg):
    """
    测试函数

    Args:
        cfg: 测试配置对象

    Returns:
        results: 测试结果字典
    """
    # 创建保存目录
    os.makedirs(cfg.save_dir, exist_ok=True)
    diff_dir = os.path.join(cfg.save_dir, 'differences')
    os.makedirs(diff_dir, exist_ok=True)

    print("=" * 80)
    print("UNetFormer_LWGANet_L2 模型测试")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"模型路径: {cfg.model_path}")
    print(f"图像尺寸: {cfg.img_size}x{cfg.img_size}")
    print("=" * 80)

    # ===== [1/4] 加载模型 =====
    print("\n[1/4] 加载模型...")
    model = load_model(cfg)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数量: {total_params / 1e6:.2f}M")

    # ===== [2/4] 创建测试数据集 =====
    print("\n[2/4] 创建测试数据集...")
    test_dataset = HanfengDataset(
        cfg.data_root,
        cfg.test_mode,
        get_test_transforms(cfg.img_size)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )
    print(f"✓ 测试集: {len(test_dataset)} 个样本")

    # ===== [3/4] 开始测试 =====
    print("\n[3/4] 开始测试...")
    ious, dices, f1s, precisions, recalls = [], [], [], [], []
    iou_records = []  # 记录每个图像的IoU和Dice

    pbar = tqdm(test_loader, desc='Testing')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)  # (B, H, W, 1) -> (B, 1, H, W)

        # 前向传播
        outputs = model(images)

        # 提取主输出用于计算指标
        if isinstance(outputs, (list, tuple)):
            pred_for_metric = outputs[0]
        else:
            pred_for_metric = outputs

        # 计算指标
        iou, dice, f1 = cal_metric(pred_for_metric, masks)

        # 计算精确率和召回率
        pred = (torch.sigmoid(pred_for_metric) > 0.5).float()
        pred_flat, mask_flat = pred.view(-1), masks.view(-1)
        tp = (pred_flat * mask_flat).sum()
        fp = (pred_flat * (1 - mask_flat)).sum()
        fn = ((1 - pred_flat) * mask_flat).sum()

        precision = (tp / (tp + fp + 1e-8)).item()
        recall = (tp / (tp + fn + 1e-8)).item()

        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)
        precisions.append(precision)
        recalls.append(recall)

        pbar.set_postfix({'IoU': f'{iou:.4f}', 'Dice': f'{dice:.4f}'})

        # ===== 保存预测结果 =====
        if cfg.save_predictions or cfg.save_comparisons:
            save_prediction(images, masks, outputs, meta, batch_idx, cfg)

        # ===== 保存差异图像和记录 =====
        pred_binary = (torch.sigmoid(pred_for_metric) > 0.5).float()
        for i in range(images.shape[0]):
            # 获取文件名
            if 'filename' in meta:
                filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
            else:
                filename = f'sample_{batch_idx * cfg.batch_size + i}'
            base_name = os.path.splitext(filename)[0]

            # 保存差异图像
            mask_np = masks[i, 0].cpu().numpy()
            pred_np = pred_binary[i, 0].cpu().numpy()

            # 创建彩色差异图：绿色(TP)、红色(FP)、蓝色(FN)、黑色(TN)
            diff_img = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
            diff_img[(pred_np == 1) & (mask_np == 1)] = [0, 255, 0]  # TP: 绿色
            diff_img[(pred_np == 1) & (mask_np == 0)] = [0, 0, 255]  # FP: 红色
            diff_img[(pred_np == 0) & (mask_np == 1)] = [255, 0, 0]  # FN: 蓝色

            cv2.imwrite(os.path.join(diff_dir, f"{base_name}_diff.png"), diff_img)

            # 记录每个图像的指标
            iou_records.append(f"{base_name},{iou:.4f},{dice:.4f}\n")

    # ===== [4/4] 计算最终结果 =====
    print("\n[4/4] 计算最终结果...")
    results = {
        'IoU': np.mean(ious),
        'Dice': np.mean(dices),
        'F1': np.mean(f1s),
        'Precision': np.mean(precisions),
        'Recall': np.mean(recalls),
        'IoU_std': np.std(ious),
        'Dice_std': np.std(dices),
        'F1_std': np.std(f1s),
        'Precision_std': np.std(precisions),
        'Recall_std': np.std(recalls)
    }

    # ===== 打印结果 =====
    print("\n" + "=" * 80)
    print("测试结果 - UNetFormer_LWGANet_L2")
    print("=" * 80)
    print(f"IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}")
    print(f"Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}")
    print(f"F1:        {results['F1']:.4f} ± {results['F1_std']:.4f}")
    print(f"Precision: {results['Precision']:.4f} ± {results['Precision_std']:.4f}")
    print(f"Recall:    {results['Recall']:.4f} ± {results['Recall_std']:.4f}")
    print("=" * 80)

    # ===== 保存结果到文件 =====
    results_path = os.path.join(cfg.save_dir, 'test_results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("UNetFormer_LWGANet_L2 Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model: {cfg.model_path}\n")
        f.write(f"Test samples: {len(test_dataset)}\n")
        f.write(f"Image size: {cfg.img_size}x{cfg.img_size}\n")
        f.write("=" * 50 + "\n\n")
        f.write("Average Metrics:\n")
        f.write(f"  IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}\n")
        f.write(f"  Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}\n")
        f.write(f"  F1:        {results['F1']:.4f} ± {results['F1_std']:.4f}\n")
        f.write(f"  Precision: {results['Precision']:.4f} ± {results['Precision_std']:.4f}\n")
        f.write(f"  Recall:    {results['Recall']:.4f} ± {results['Recall_std']:.4f}\n")
    print(f"\n✓ 结果已保存到: {results_path}")

    # ===== 保存每个图像的指标 =====
    metrics_csv_path = os.path.join(cfg.save_dir, 'metrics_per_image.csv')
    with open(metrics_csv_path, 'w', encoding='utf-8') as f:
        f.write("Image,IoU,Dice\n")
        f.writelines(iou_records)
    print(f"✓ 每个图像的指标已保存到: {metrics_csv_path}")

    # ===== 输出保存路径信息 =====
    if cfg.save_predictions:
        print(f"✓ 预测结果已保存到: {os.path.join(cfg.save_dir, 'predictions')}")
    if cfg.save_comparisons:
        print(f"✓ 对比图已保存到: {os.path.join(cfg.save_dir, 'comparisons')}")
    print(f"✓ 差异图像已保存到: {diff_dir}")

    return results


def main():
    """主函数"""
    cfg = TestConfig()

    # 检查模型文件是否存在
    if not os.path.exists(cfg.model_path):
        print(f"错误: 模型文件不存在 - {cfg.model_path}")
        print(f"请先运行 train_lwganet_l2.py 训练模型")
        print(f"或者修改 TestConfig.model_path 指向正确的模型路径")
        return

    # 运行测试
    test(cfg)


if __name__ == '__main__':
    main()
