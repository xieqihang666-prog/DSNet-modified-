"""
CS²-Net-Stripe 测试脚本
基于 UNeXt-Stripe 测试流程，替换为 CS²-Net 模型
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2
from pathlib import Path

# CS²-Net 模型和损失函数
from models.CSNet.csnet import CSNet
from utils.csnet_losses import CS2NetLoss

# 沿用 UNeXt-Stripe 的数据集和指标
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    """测试配置"""
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"  # 或 "test"

    # 模型配置
    num_classes = 1
    input_channels = 3
    img_size = 224

    # 测试配置
    batch_size = 1  # 测试时使用 batch_size=1 便于可视化
    num_workers = 0
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 模型路径
    checkpoint_path = "./checkpoints/cs2net_stripe/best.pth"

    # 输出路径
    output_dir = "./results/cs2net_stripe"
    save_predictions = True  # 是否保存预测结果


def get_test_transforms(img_size=224):
    """测试数据预处理（沿用 UNeXt-Stripe）"""
    return Compose([
        Resize(img_size, img_size),
        Normalize(
            mean=[0.105, 0.105, 0.105],
            std=[0.203, 0.203, 0.203],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def load_checkpoint(model, checkpoint_path, device):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  - Best Dice: {checkpoint.get('best_dice', 'N/A'):.4f}")

    return model


def save_prediction(image, mask, pred, save_path, threshold=0.5):
    """
    保存预测结果的可视化图像
    Args:
        image: 原始图像 tensor [C, H, W]
        mask: 真实标签 tensor [C, H, W]
        pred: 预测结果 tensor [C, H, W]
        save_path: 保存路径
        threshold: 二值化阈值
    """
    # 转换为 numpy 并反归一化
    mean = np.array([0.105, 0.105, 0.105])
    std = np.array([0.203, 0.203, 0.203])

    image_np = image.cpu().numpy().transpose(1, 2, 0)
    image_np = (image_np * std + mean) * 255.0
    image_np = np.clip(image_np, 0, 255).astype(np.uint8)

    # 转换 mask 和 pred
    mask_np = (mask.cpu().numpy().squeeze() * 255).astype(np.uint8)
    pred_np = (pred.cpu().numpy().squeeze() * 255).astype(np.uint8)
    pred_binary = ((pred.cpu().numpy().squeeze() > threshold) * 255).astype(np.uint8)

    # 拼接图像: 原图 | GT | 预测(连续) | 预测(二值)
    h, w = mask_np.shape
    canvas = np.zeros((h, w * 4, 3), dtype=np.uint8)

    # 原图
    canvas[:, 0:w, :] = image_np

    # GT (绿色通道)
    canvas[:, w:2*w, 1] = mask_np

    # 预测(连续值, 红色通道)
    canvas[:, 2*w:3*w, 2] = pred_np

    # 预测(二值, 蓝色通道)
    canvas[:, 3*w:4*w, 0] = pred_binary

    cv2.imwrite(str(save_path), canvas)


@torch.no_grad()
def test_cs2net():
    """CS²-Net 测试主函数"""
    cfg = TestConfig()

    # 创建输出目录
    if cfg.save_predictions:
        os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 80)
    print("CS²-Net-Stripe 测试")
    print("=" * 80)

    # ===== 数据集 =====
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    print(f"测试集: {len(test_dataset)}")

    # ===== 模型 =====
    model = CSNet(num_classes=cfg.num_classes, input_channels=cfg.input_channels).to(cfg.device)
    model = load_checkpoint(model, cfg.checkpoint_path, cfg.device)
    model.eval()

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # ===== 损失函数 =====
    criterion = CS2NetLoss().to(cfg.device)

    # ===== 测试 =====
    losses, ious, dices, f1s = [], [], [], []
    loss_details = {
        'total': [],
        'mse': [],
        'dice': []
    }

    pbar = tqdm(test_loader, desc='Testing')
    for idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss, loss_dict = criterion(outputs, masks)

        # 记录损失
        for key in loss_dict:
            if key in loss_details:
                loss_details[key].append(loss_dict[key])

        # 计算指标
        iou, dice, f1 = cal_metric(outputs, masks)

        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

        pbar.set_postfix({
            'Dice': f'{dice:.4f}',
            'IoU': f'{iou:.4f}',
            'F1': f'{f1:.4f}'
        })

        # 保存预测结果
        if cfg.save_predictions:
            filename = meta['filename'][0] if 'filename' in meta else f'test_{idx:04d}.png'
            save_path = Path(cfg.output_dir) / filename
            save_prediction(
                images[0],
                masks[0],
                outputs[0],
                save_path
            )

    # ===== 统计结果 =====
    print("\n" + "=" * 80)
    print("测试结果统计:")
    print("=" * 80)
    print(f"平均 Loss:  {np.mean(losses):.4f} ± {np.std(losses):.4f}")
    print(f"平均 IoU:   {np.mean(ious):.4f} ± {np.std(ious):.4f}")
    print(f"平均 Dice:  {np.mean(dices):.4f} ± {np.std(dices):.4f}")
    print(f"平均 F1:    {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print("-" * 80)

    # 详细损失
    for key in loss_details:
        if loss_details[key]:
            print(f"平均 {key} Loss: {np.mean(loss_details[key]):.4f} ± {np.std(loss_details[key]):.4f}")

    print("=" * 80)

    # 保存统计结果
    if cfg.save_predictions:
        stats_path = Path(cfg.output_dir) / 'test_stats.txt'
        with open(stats_path, 'w') as f:
            f.write("=" * 80 + "\n")
            # f.write("CS²-Net-Stripe 测试结果\n")
            f.write("=" * 80 + "\n")
            f.write(f"测试集大小: {len(test_dataset)}\n")
            f.write(f"平均 Loss:  {np.mean(losses):.4f} ± {np.std(losses):.4f}\n")
            f.write(f"平均 IoU:   {np.mean(ious):.4f} ± {np.std(ious):.4f}\n")
            f.write(f"平均 Dice:  {np.mean(dices):.4f} ± {np.std(dices):.4f}\n")
            f.write(f"平均 F1:    {np.mean(f1s):.4f} ± {np.std(f1s):.4f}\n")

            for key in loss_details:
                if loss_details[key]:
                    f.write(f"平均 {key} Loss: {np.mean(loss_details[key]):.4f} ± {np.std(loss_details[key]):.4f}\n")

        print(f"\n统计结果已保存至: {stats_path}")

    return {
        'loss': np.mean(losses),
        'iou': np.mean(ious),
        'dice': np.mean(dices),
        'f1': np.mean(f1s)
    }


if __name__ == '__main__':
    test_cs2net()
