"""
Swin Transformer 测试脚本 - Hanfeng 焊缝数据集

SwinSegmentation: SwinTransformer 骨干（swin_transformer.py）+ 轻量解码器。
骨干输出 7×7 特征图，解码至 224×224 分割结果。
"""
from thop import profile
import time
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2

from train_swin import SwinSegmentation   # 复用训练脚本中的模型定义
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"

    num_classes = 1
    input_channels = 3
    img_size = 224
    variant = 'tiny'      # 'tiny' | 'small' | 'base'

    model_path = "./checkpoints/SwinTransformer/best.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    num_workers = 0

    save_dir = "./checkpoints/swin"
    save_predictions = True
    save_comparisons = True


def get_test_transforms(img_size=224):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
        ToTensorV2()
    ])


def load_model(cfg):
    model = SwinSegmentation(variant=cfg.variant, img_size=cfg.img_size,
                             num_classes=cfg.num_classes).to(cfg.device)

    checkpoint = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    epoch     = checkpoint.get('epoch', 'unknown')
    best_dice = checkpoint.get('best_dice', 0.0)
    print(f"✓ 加载模型: {cfg.model_path}")
    print(f"  Epoch: {epoch}, Best Dice: {best_dice:.4f}")

    return model


def save_prediction(images, masks, outputs, meta, batch_idx, cfg):
    """保存预测结果和对比图"""
    pred = torch.sigmoid(outputs)
    pred_binary = (pred > 0.5).float()

    for i in range(images.shape[0]):
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = img * np.array([0.203, 0.203, 0.203]) + np.array([0.105, 0.105, 0.105])
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

        mask   = masks[i, 0].cpu().numpy()
        pred_np = pred_binary[i, 0].cpu().numpy()

        if 'filename' in meta:
            filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
        else:
            filename = f'sample_{batch_idx * cfg.batch_size + i}'
        filename = os.path.splitext(filename)[0]

        pred_path = os.path.join(cfg.save_dir, 'predictions', f'{filename}_pred.png')
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
        cv2.imwrite(pred_path, (pred_np * 255).astype(np.uint8))

        if cfg.save_comparisons:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img);               axes[0].set_title('Input');                          axes[0].axis('off')
            axes[1].imshow(mask, cmap='gray'); axes[1].set_title('GT');                             axes[1].axis('off')
            axes[2].imshow(pred_np, cmap='gray'); axes[2].set_title(f'Pred (Swin-{cfg.variant})'); axes[2].axis('off')

            overlay = img.copy()
            overlay[mask > 0.5] = [0, 255, 0]
            overlay[pred_np > 0.5] = [255, 0, 0]
            overlay[(mask > 0.5) & (pred_np > 0.5)] = [255, 255, 0]
            axes[3].imshow(overlay); axes[3].set_title('Overlay (GT:Green, Pred:Red)'); axes[3].axis('off')

            plt.tight_layout()
            comp_path = os.path.join(cfg.save_dir, 'comparisons', f'{filename}_compare.png')
            os.makedirs(os.path.dirname(comp_path), exist_ok=True)
            plt.savefig(comp_path, dpi=100, bbox_inches='tight')
            plt.close()


@torch.no_grad()
def test(cfg):
    os.makedirs(cfg.save_dir, exist_ok=True)
    diff_dir = os.path.join(cfg.save_dir, 'differences')
    os.makedirs(diff_dir, exist_ok=True)

    print("=" * 80)
    print("Swin Transformer 模型测试 - Hanfeng 焊缝数据集")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"模型路径: {cfg.model_path}")
    print(f"变体: {cfg.variant} | 图像尺寸: {cfg.img_size}x{cfg.img_size}")
    print(f"测试模式: {cfg.test_mode}")
    print("=" * 80)

    infer_time   = 0.0
    infer_images = 0
    warmup_batches = 10

    # [1/4] 加载模型
    print("\n[1/4] 加载模型...")
    model = load_model(cfg)
    model.eval()

    # 计算 GFLOPs（thop）
    dummy = torch.randn(1, cfg.input_channels, cfg.img_size, cfg.img_size).to(cfg.device)
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    gflops = (macs * 2) / 1e9
    print(f"✓ GFLOPs (@1x{cfg.img_size}): {gflops:.3f}G")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数量: {total_params / 1e6:.2f}M")

    # [2/4] 创建测试数据集
    print("\n[2/4] 创建测试数据集...")
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader  = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    print(f"✓ 测试集: {len(test_dataset)} 个样本")

    # [3/4] 开始测试
    print("\n[3/4] 开始测试...")
    ious, dices, f1s, precisions, recalls = [], [], [], [], []
    iou_records = []

    pbar = tqdm(test_loader, desc='Testing')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(cfg.device)
        masks  = masks.to(cfg.device).permute(0, 3, 1, 2)

        # warmup：只跑前向，不计时，不收集指标
        if batch_idx < warmup_batches:
            _ = model(images)
            # continue

        # 计时推理
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(images)
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        infer_time   += (t1 - t0)
        infer_images += images.size(0)

        iou, dice, f1 = cal_metric(outputs, masks)

        pred = (torch.sigmoid(outputs) > 0.5).float()
        pred_flat, mask_flat = pred.view(-1), masks.view(-1)
        tp = (pred_flat * mask_flat).sum()
        fp = (pred_flat * (1 - mask_flat)).sum()
        fn = ((1 - pred_flat) * mask_flat).sum()

        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)
        precisions.append((tp / (tp + fp + 1e-8)).item())
        recalls.append((tp / (tp + fn + 1e-8)).item())

        pbar.set_postfix({'IoU': f'{iou:.4f}', 'Dice': f'{dice:.4f}'})

        if cfg.save_predictions or cfg.save_comparisons:
            save_prediction(images, masks, outputs, meta, batch_idx, cfg)

        for i in range(images.shape[0]):
            if 'filename' in meta:
                filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
            else:
                filename = f'sample_{batch_idx * cfg.batch_size + i}'
            base_name = os.path.splitext(filename)[0]

            mask_np = masks[i, 0].cpu().numpy()
            pred_np = pred[i, 0].cpu().numpy()

            diff_img = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
            diff_img[(pred_np == 1) & (mask_np == 1)] = [0, 255, 0]   # TP: 绿色
            diff_img[(pred_np == 1) & (mask_np == 0)] = [0, 0, 255]   # FP: 红色
            diff_img[(pred_np == 0) & (mask_np == 1)] = [255, 0, 0]   # FN: 蓝色

            cv2.imwrite(os.path.join(diff_dir, f"{base_name}_diff.png"), diff_img)
            iou_records.append(f"{base_name},{iou:.4f}\n")

    # 计算 FPS 和延迟
    fps    = infer_images / infer_time
    lat_ms = (infer_time / infer_images) * 1000
    print(f"✓ FPS (pure inference): {fps:.2f}")
    print(f"✓ Latency per image: {lat_ms:.2f} ms")

    # [4/4] 计算最终结果
    print("\n[4/4] 计算最终结果...")
    results = {
        'IoU':       np.mean(ious),
        'Dice':      np.mean(dices),
        'F1':        np.mean(f1s),
        'Precision': np.mean(precisions),
        'Recall':    np.mean(recalls),
        'IoU_std':   np.std(ious),
        'Dice_std':  np.std(dices),
    }

    print("\n" + "=" * 80)
    print(f"测试结果 - Swin Transformer ({cfg.variant})")
    print("=" * 80)
    print(f"IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}")
    print(f"Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}")
    print(f"F1:        {results['F1']:.4f}")
    print(f"Precision: {results['Precision']:.4f}")
    print(f"Recall:    {results['Recall']:.4f}")
    print("=" * 80)

    results_path = os.path.join(cfg.save_dir, 'test_results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write(f"Swin Transformer ({cfg.variant}) Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model: {cfg.model_path}\n")
        f.write(f"Variant: {cfg.variant}\n")
        f.write(f"Test samples: {len(test_dataset)}\n")
        f.write(f"Image size: {cfg.img_size}x{cfg.img_size}\n")
        f.write(f"GFLOPs: {gflops:.3f}G\n")
        f.write(f"Params: {total_params / 1e6:.2f}M\n")
        f.write(f"FPS: {fps:.2f}\n")
        f.write(f"Latency: {lat_ms:.2f} ms\n")
        f.write("=" * 50 + "\n\n")
        f.write("Average Metrics:\n")
        f.write(f"  IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}\n")
        f.write(f"  Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}\n")
        f.write(f"  F1:        {results['F1']:.4f}\n")
        f.write(f"  Precision: {results['Precision']:.4f}\n")
        f.write(f"  Recall:    {results['Recall']:.4f}\n")
    print(f"\n✓ 结果已保存到: {results_path}")

    with open(os.path.join(cfg.save_dir, 'iou_per_image.csv'), 'w') as f:
        f.write("Image,IoU\n")
        f.writelines(iou_records)

    if cfg.save_predictions:
        print(f"✓ 预测结果已保存到: {os.path.join(cfg.save_dir, 'predictions')}")
    if cfg.save_comparisons:
        print(f"✓ 对比图已保存到: {os.path.join(cfg.save_dir, 'comparisons')}")
    print(f"✓ 差异图像已保存到: {diff_dir}")
    print(f"✓ 每个图像的IoU已保存到: {os.path.join(cfg.save_dir, 'iou_per_image.csv')}")

    return results


def main():
    cfg = TestConfig()
    if not os.path.exists(cfg.model_path):
        print(f"错误: 模型文件不存在 - {cfg.model_path}")
        print(f"请先运行 train_swin.py 训练模型")
        return
    test(cfg)


if __name__ == '__main__':
    main()
