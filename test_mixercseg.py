"""
MixerCSeg 测试脚本 - Hanfeng 焊缝数据集

模型: MixerCSeg (VSSEncoder + SRFModule)
骨干: VSSEncoder (VMamba/Mamba-based Visual State Space)
解码器: SRFModule (Spatial Refinement with attention-based upsampling)
损失函数: bce_dice — 0.87 * BCEWithLogitsLoss + 0.13 * DiceLoss

输出:
  - predictions/      : 二值预测图
  - comparisons/      : 四联图（原图 / GT / 预测 / Overlay）
  - differences/      : 彩色差异图（绿=TP, 红=FP, 蓝=FN）
  - iou_per_image.csv : 每张图的 IoU
  - test_results.txt  : 汇总指标（IoU / Dice / F1 / Precision / Recall / FPS）
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# =====================================================================
# MixerCSeg 路径注册（与训练脚本相同）
# =====================================================================
_MIXERCSEG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'models', 'MixerCSeg')
if _MIXERCSEG_DIR not in sys.path:
    sys.path.insert(0, _MIXERCSEG_DIR)

from models import build_MixerCSeg

# =====================================================================
# 标准库 & 项目级导入
# =====================================================================
from thop import profile
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2
from types import SimpleNamespace

from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    """测试配置"""
    data_root  = r"D:\github\DSNet-main\data\hanfeng"
    test_mode  = "testval"

    # 模型参数（与训练脚本一致）
    input_channels = 3
    img_size = 512   # 必须与训练时一致（SRFModule 解码器固定输出尺寸）

    # 原始损失权重（用于重建 criterion，测试阶段不计算 loss 但需重建模型结构）
    BCELoss_ratio  = 0.87
    DiceLoss_ratio = 0.13

    # 测试配置
    model_path = "./checkpoints/mixercseg/best.pth"
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    num_workers = 0

    # 保存设置
    save_dir         = "./checkpoints/mixercseg"
    save_predictions = True
    save_comparisons = True


def get_test_transforms(img_size=512):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105, 0.105, 0.105],
                  std=[0.203, 0.203, 0.203],
                  max_pixel_value=255.0),
        ToTensorV2()
    ])


def load_model(cfg):
    """重建模型结构并加载权重"""
    model_args = SimpleNamespace(
        device=cfg.device,
        BCELoss_ratio=cfg.BCELoss_ratio,
        DiceLoss_ratio=cfg.DiceLoss_ratio,
        load_width=cfg.img_size,
        load_height=cfg.img_size,
    )
    model, _ = build_MixerCSeg(model_args)

    checkpoint = torch.load(cfg.model_path,
                            map_location=cfg.device,
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    epoch     = checkpoint.get('epoch', 'unknown')
    best_dice = checkpoint.get('best_dice', 0.0)
    print(f"✓ 加载模型: {cfg.model_path}")
    print(f"  Epoch: {epoch}, Best Dice: {best_dice:.4f}")

    return model


def save_prediction(images, masks, outputs, meta, batch_idx, cfg):
    """保存预测图与四联对比图"""
    pred        = torch.sigmoid(outputs)
    pred_binary = (pred > 0.5).float()

    for i in range(images.shape[0]):
        # 反归一化还原原始图像
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = img * np.array([0.203, 0.203, 0.203]) + np.array([0.105, 0.105, 0.105])
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

        mask_np  = masks[i, 0].cpu().numpy()
        pred_np  = pred_binary[i, 0].cpu().numpy()

        # 文件名
        if 'filename' in meta:
            filename = (meta['filename'][i]
                        if isinstance(meta['filename'], list)
                        else meta['filename'])
        else:
            filename = f'sample_{batch_idx * cfg.batch_size + i}'
        filename = os.path.splitext(filename)[0]

        # 保存二值预测图
        pred_path = os.path.join(cfg.save_dir, 'predictions', f'{filename}_pred.png')
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
        cv2.imwrite(pred_path, (pred_np * 255).astype(np.uint8))

        # 保存四联对比图
        if cfg.save_comparisons:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            axes[0].imshow(img)
            axes[0].set_title('Input')
            axes[0].axis('off')

            axes[1].imshow(mask_np, cmap='gray')
            axes[1].set_title('GT')
            axes[1].axis('off')

            axes[2].imshow(pred_np, cmap='gray')
            axes[2].set_title('Prediction (MixerCSeg)')
            axes[2].axis('off')

            overlay = img.copy()
            overlay[mask_np > 0.5]                            = [0,   255, 0]    # GT: 绿
            overlay[pred_np > 0.5]                            = [255, 0,   0]    # Pred: 红
            overlay[(mask_np > 0.5) & (pred_np > 0.5)]        = [255, 255, 0]    # 重叠: 黄
            axes[3].imshow(overlay)
            axes[3].set_title('Overlay (GT:Green, Pred:Red)')
            axes[3].axis('off')

            plt.tight_layout()
            comp_path = os.path.join(cfg.save_dir, 'comparisons',
                                     f'{filename}_compare.png')
            os.makedirs(os.path.dirname(comp_path), exist_ok=True)
            plt.savefig(comp_path, dpi=100, bbox_inches='tight')
            plt.close()


@torch.no_grad()
def test(cfg):
    """测试主函数"""
    os.makedirs(cfg.save_dir, exist_ok=True)
    diff_dir = os.path.join(cfg.save_dir, 'differences')
    os.makedirs(diff_dir, exist_ok=True)

    print("=" * 80)
    print("MixerCSeg 模型测试")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"模型路径: {cfg.model_path}")
    print(f"图像尺寸: {cfg.img_size}×{cfg.img_size}")
    print(f"测试模式: {cfg.test_mode}")
    print("=" * 80)

    infer_time   = 0.0
    infer_images = 0
    warmup_batches = 10

    # ── 1. 加载模型 ──────────────────────────────────────────────────
    print("\n[1/4] 加载模型...")
    model = load_model(cfg)
    model.eval()

    # GFLOPs & 参数量（以 1 张 img_size×img_size 为基准）
    dummy = torch.randn(1, cfg.input_channels,
                        cfg.img_size, cfg.img_size).to(cfg.device)
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    gflops  = (macs * 2) / 1e9
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ GFLOPs (@1×{cfg.img_size}): {gflops:.3f}G")
    print(f"✓ 模型参数量: {total_params / 1e6:.2f}M")

    # ── 2. 数据集 ─────────────────────────────────────────────────────
    print("\n[2/4] 创建测试数据集...")
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode,
                                  get_test_transforms(cfg.img_size))
    test_loader  = DataLoader(test_dataset, batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers)
    print(f"✓ 测试集: {len(test_dataset)} 个样本")

    # ── 3. 推理 ───────────────────────────────────────────────────────
    print("\n[3/4] 开始测试...")
    ious, dices, f1s, precisions, recalls = [], [], [], [], []
    iou_records = []

    pbar = tqdm(test_loader, desc='Testing')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(cfg.device)
        masks  = masks.to(cfg.device).permute(0, 3, 1, 2) / 255.0

        # GPU 预热（不计入计时）
        if batch_idx < warmup_batches:
            _ = model(images)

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

        pred_sig  = torch.sigmoid(outputs)
        pred_bin  = (pred_sig > 0.5).float()
        pred_flat = pred_bin.view(-1)
        mask_flat = masks.view(-1)
        tp = (pred_flat * mask_flat).sum()
        fp = (pred_flat * (1 - mask_flat)).sum()
        fn = ((1 - pred_flat) * mask_flat).sum()

        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)
        precisions.append((tp / (tp + fp + 1e-8)).item())
        recalls.append((tp / (tp + fn + 1e-8)).item())

        pbar.set_postfix({'IoU': f'{iou:.4f}', 'Dice': f'{dice:.4f}'})

        # 保存预测图与对比图
        if cfg.save_predictions:
            save_prediction(images, masks, outputs, meta, batch_idx, cfg)

        # 彩色差异图 & 每张 IoU 记录
        for i in range(images.shape[0]):
            if 'filename' in meta:
                filename = (meta['filename'][i]
                            if isinstance(meta['filename'], list)
                            else meta['filename'])
            else:
                filename = f'sample_{batch_idx * cfg.batch_size + i}'
            base_name = os.path.splitext(filename)[0]

            mask_np = masks[i, 0].cpu().numpy()
            pred_np = pred_bin[i, 0].cpu().numpy()

            # TP=绿, FP=红, FN=蓝, TN=黑
            diff_img = np.zeros((pred_np.shape[0], pred_np.shape[1], 3),
                                dtype=np.uint8)
            diff_img[(pred_np == 1) & (mask_np == 1)] = [0,   255, 0]
            diff_img[(pred_np == 1) & (mask_np == 0)] = [0,   0,   255]
            diff_img[(pred_np == 0) & (mask_np == 1)] = [255, 0,   0]

            cv2.imwrite(os.path.join(diff_dir, f'{base_name}_diff.png'), diff_img)
            iou_records.append(f"{base_name},{iou:.4f}\n")

    # ── 4. 汇总结果 ───────────────────────────────────────────────────
    fps    = infer_images / infer_time
    lat_ms = (infer_time / infer_images) * 1000
    print(f"✓ FPS (pure inference): {fps:.2f}")
    print(f"✓ Latency per image:    {lat_ms:.2f} ms")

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
    print("测试结果 - MixerCSeg")
    print("=" * 80)
    print(f"IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}")
    print(f"Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}")
    print(f"F1:        {results['F1']:.4f}")
    print(f"Precision: {results['Precision']:.4f}")
    print(f"Recall:    {results['Recall']:.4f}")
    print(f"FPS:       {fps:.2f}  |  Latency: {lat_ms:.2f} ms")
    print("=" * 80)

    # 保存汇总结果
    results_path = os.path.join(cfg.save_dir, 'test_results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("MixerCSeg 测试结果\n")
        f.write("=" * 60 + "\n\n")
        f.write("模型配置:\n")
        f.write("  - 模型: MixerCSeg (VSSEncoder + SRFModule)\n")
        f.write("  - 骨干: VSSEncoder (VMamba/Mamba Visual State Space)\n")
        f.write("  - 解码器: SRFModule (Spatial Refinement + attention)\n")
        f.write(f"  - 损失函数: bce_dice "
                f"(BCE×{cfg.BCELoss_ratio} + DiceLoss×{cfg.DiceLoss_ratio})\n")
        f.write("  - 数据集: 汉锋激光条纹数据集\n\n")
        f.write("训练参数:\n")
        f.write("  - batch_size:     4\n")
        f.write("  - learning_rate:  5e-4  (Mamba架构推荐值)\n")
        f.write(f"  - img_size:       {cfg.img_size}×{cfg.img_size}\n")
        f.write("  - 数据增强: 贝叶斯调优参数\n\n")
        f.write("=" * 60 + "\n")
        f.write(f"模型路径:   {cfg.model_path}\n")
        f.write(f"测试样本数: {len(test_dataset)}\n")
        f.write(f"图像尺寸:   {cfg.img_size}×{cfg.img_size}\n")
        f.write(f"GFLOPs:     {gflops:.3f}G\n")
        f.write(f"参数量:     {total_params / 1e6:.2f}M\n")
        f.write(f"FPS:        {fps:.2f}\n")
        f.write(f"Latency:    {lat_ms:.2f} ms\n")
        f.write("=" * 60 + "\n\n")
        f.write("测试指标:\n")
        for k, v in results.items():
            f.write(f"  {k}: {v:.4f}\n")
    print(f"\n✓ 结果已保存到: {results_path}")

    # 保存每张图的 IoU
    iou_csv = os.path.join(cfg.save_dir, 'iou_per_image.csv')
    with open(iou_csv, 'w') as f:
        f.write("Image,IoU\n")
        f.writelines(iou_records)

    if cfg.save_predictions:
        print(f"✓ 预测结果已保存到: {os.path.join(cfg.save_dir, 'predictions')}")
    if cfg.save_comparisons:
        print(f"✓ 对比图已保存到:   {os.path.join(cfg.save_dir, 'comparisons')}")
    print(f"✓ 差异图像已保存到: {diff_dir}")
    print(f"✓ 每张图 IoU 已保存到: {iou_csv}")

    return results


def main():
    cfg = TestConfig()

    if not os.path.exists(cfg.model_path):
        print(f"❌ 错误: 模型文件不存在 - {cfg.model_path}")
        print(f"\n请先运行训练脚本:")
        print(f"  python train_mixercseg.py")
        print(f"\n训练完成后，最佳模型会保存到:")
        print(f"  {cfg.model_path}")
        return

    test(cfg)


if __name__ == '__main__':
    main()
