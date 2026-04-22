"""
UNeXt-Stripe 测试脚本 - 带连续性增强
测试使用贝叶斯调优最佳参数训练的模型

贝叶斯调优最佳参数:
- batch_size: 8
- learning_rate: 0.00459
- loss_dice_weight: 1.570
- loss_topo_weight: 0.785
- loss_dir_weight: 0.605
- loss_direction: vertical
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
# from models.UNeXt.SLE_UNet import SLEUNet as UNext_Stripe
# from models.UNeXt.Custom_Symmetric_UNet_Lightweight_ImageFmt import CustomSymmetricUNetLightweight as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_A_NoShift import AblationA_NoShift as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_B_SimpleEdgeDecoder import AblationB_SimpleEdgeDecoder as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_C_EdgeDecoderNoAttention import AblationC_EdgeDecoderNoAttention as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_D_SingleBranchEdge import AblationD_SingleBranchEdge as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_E_NoSkipConnection import AblationE_NoSkipConnection as UNext_Stripe
from models.UNeXt.ablation_exp.Ablation_F_StdConv import AblationF_StdConv as UNext_Stripe
# from models.UNeXt.ablation_exp.Ablation_G_NoMLP import AblationG_NoMLP as UNext_Stripe



from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    """测试配置 - 使用贝叶斯调优最佳参数训练的模型"""
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"

    # 模型参数（与训练脚本一致）
    num_classes = 1
    input_channels = 3
    img_size = 224  # 固定图像尺寸（贝叶斯调优）

    # 测试配置
    # model_path = "./checkpoints/unext_stripe_continuity/best.pth"
    # model_path = "./checkpoints/unext_Ablation_A_NoShift/best.pth"
    # model_path = "./checkpoints/unext_Ablation_B_SimpleEdgeDecoder/best.pth"
    # model_path = "./checkpoints/unext_Ablation_C_EdgeDecoderNoAttention/best.pth"
    # model_path = "./checkpoints/unext_Ablation_D_SingleBranchEdge/best.pth"
    # model_path = "./checkpoints/unext_Ablation_E_NoSkipConnection/best.pth"
    model_path = "./checkpoints/unext_Ablation_F_StdConv/best.pth"
    # model_path = "./checkpoints/unext_Ablation_G_NoMLP/best.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1  # 测试时逐个样本处理
    num_workers = 0

    # 保存设置
    # save_dir = "./results/unext_stripe_continuity"
    # save_dir = "./checkpoints/unext_Ablation_A_NoShift"
    # save_dir = "./checkpoints/unext_Ablation_B_SimpleEdgeDecoder"
    # save_dir = "./checkpoints/unext_Ablation_C_EdgeDecoderNoAttention"
    # save_dir = "./checkpoints/unext_Ablation_D_SingleBranchEdge"
    # save_dir = "./checkpoints/unext_Ablation_E_NoSkipConnection"
    save_dir = "./checkpoints/unext_Ablation_F_StdConv"
    # save_dir = "./checkpoints/unext_Ablation_G_NoMLP"
    # save_dir = "./checkpoints/unext_stripe_continuity"
    save_predictions = True
    save_comparisons = True


def get_test_transforms(img_size=224):
    """
    测试数据预处理（与训练脚本一致）
    - 图像尺寸: 224×224（贝叶斯调优固定值）
    - 归一化: mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203]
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
    model = UNext_Stripe(num_classes=cfg.num_classes, input_channels=cfg.input_channels).to(cfg.device)
    checkpoint = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    epoch = checkpoint.get('epoch', 'unknown')
    best_dice = checkpoint.get('best_dice', 0.0)
    print(f"✓ 加载模型: {cfg.model_path}")
    print(f"  Epoch: {epoch}, Best Dice: {best_dice:.4f}")

    return model


def save_prediction(images, masks, outputs, meta, batch_idx, cfg):
    """保存预测结果和对比图"""
    pred = torch.sigmoid(outputs)
    pred_binary = (pred > 0.5).float()

    for i in range(images.shape[0]):
        # 反归一化
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = img * np.array([0.203, 0.203, 0.203]) + np.array([0.105, 0.105, 0.105])
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

        mask = masks[i, 0].cpu().numpy()
        pred_np = pred_binary[i, 0].cpu().numpy()

        # 文件名
        if 'filename' in meta:
            filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
        else:
            filename = f'sample_{batch_idx * cfg.batch_size + i}'
        filename = os.path.splitext(filename)[0]

        # 保存预测
        pred_path = os.path.join(cfg.save_dir, 'predictions', f'{filename}_pred.png')
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
        cv2.imwrite(pred_path, (pred_np * 255).astype(np.uint8))

        # 保存对比图
        if cfg.save_comparisons:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            # 输入图像
            axes[0].imshow(img)
            axes[0].set_title('Input')
            axes[0].axis('off')

            # Ground Truth
            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title('GT')
            axes[1].axis('off')

            # 预测结果
            axes[2].imshow(pred_np, cmap='gray')
            axes[2].set_title('Pred (with Continuity Loss)')
            axes[2].axis('off')

            # Overlay对比图
            overlay = img.copy()
            overlay[mask > 0.5] = [0, 255, 0]          # GT: 绿色
            overlay[pred_np > 0.5] = [255, 0, 0]       # Pred: 红色
            overlay[(mask > 0.5) & (pred_np > 0.5)] = [255, 255, 0]  # 重叠: 黄色
            axes[3].imshow(overlay)
            axes[3].set_title('Overlay (GT:Green, Pred:Red)')
            axes[3].axis('off')

            plt.tight_layout()
            comp_path = os.path.join(cfg.save_dir, 'comparisons', f'{filename}_compare.png')
            os.makedirs(os.path.dirname(comp_path), exist_ok=True)
            plt.savefig(comp_path, dpi=100, bbox_inches='tight')
            plt.close()


@torch.no_grad()
def test(cfg):
    # 创建保存目录
    os.makedirs(cfg.save_dir, exist_ok=True)
    diff_dir = os.path.join(cfg.save_dir, 'differences')
    os.makedirs(diff_dir, exist_ok=True)

    print("=" * 80)
    print("UNeXt-Stripe 模型测试 - 带连续性增强（贝叶斯调优版本）")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"模型路径: {cfg.model_path}")
    print(f"图像尺寸: {cfg.img_size}×{cfg.img_size}")
    print(f"测试模式: {cfg.test_mode}")
    print("=" * 80)

    # 加载模型
    print("\n[1/4] 加载模型...")
    model = load_model(cfg)
    model.eval()
    # 计算 GFLOPs（以 1 张 224x224 为基准）
    dummy = torch.randn(1, cfg.input_channels, cfg.img_size, cfg.img_size).to(cfg.device)
    macs, params_thop = profile(model, inputs=(dummy,), verbose=False)
    gflops = (macs * 2) / 1e9   # thop 默认给 MACs，1 MAC≈2 FLOPs
    print(f"✓ GFLOPs (@1x{cfg.img_size}): {gflops:.3f}G")
    # 计时开始
    infer_time = 0.0
    infer_images = 0
    warmup_batches = 10

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数量: {total_params / 1e6:.2f}M")

    # 数据集
    print("\n[2/4] 创建测试数据集...")
    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    print(f"✓ 测试集: {len(test_dataset)} 个样本")

    # 测试
    print("\n[3/4] 开始测试...")
    ious, dices, f1s, precisions, recalls = [], [], [], [], []
    iou_records = []  # 记录每个图像的IoU

    pbar = tqdm(test_loader, desc='Testing')
    for batch_idx, (images, masks, meta) in enumerate(pbar):
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)
# 加入计时预热
        if batch_idx < warmup_batches:
            _ = model(images)
            # continue
# 等待gpu上一次全部计算完成
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
# 记录开始时间
        t0 = time.perf_counter()
        outputs = model(images)
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
# 累加推理图像数，累积推理时间
        infer_time += (t1 - t0)
        infer_images += images.size(0)
        
        iou, dice, f1 = cal_metric(outputs, masks)

        # 计算精确率和召回率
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

        # 保存预测结果
        if cfg.save_predictions:
            save_prediction(images, masks, outputs, meta, batch_idx, cfg)

        # 保存差异图像和记录IoU
        pred = (torch.sigmoid(outputs) > 0.5).float()
        for i in range(images.shape[0]):
            # 获取文件名
            if 'filename' in meta:
                filename = meta['filename'][i] if isinstance(meta['filename'], list) else meta['filename']
            else:
                filename = f'sample_{batch_idx * cfg.batch_size + i}'
            base_name = os.path.splitext(filename)[0]

            # 保存差异图像
            mask_np = masks[i, 0].cpu().numpy()
            pred_np = pred[i, 0].cpu().numpy()

            # 创建彩色差异图：绿色(TP)、红色(FP)、蓝色(FN)、黑色(TN)
            diff_img = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
            diff_img[(pred_np == 1) & (mask_np == 1)] = [0, 255, 0]  # TP: 绿色
            diff_img[(pred_np == 1) & (mask_np == 0)] = [0, 0, 255]  # FP: 红色
            diff_img[(pred_np == 0) & (mask_np == 1)] = [255, 0, 0]  # FN: 蓝色

            cv2.imwrite(os.path.join(diff_dir, f"{base_name}_diff.png"), diff_img)

            # 记录每个图像的IoU
            iou_records.append(f"{base_name},{iou:.4f}\n")
    # 计算并打印FPS和延迟
    fps = infer_images / infer_time
    lat_ms = (infer_time / infer_images) * 1000
    print(f"✓ FPS (pure inference): {fps:.2f}")
    print(f"✓ Latency per image: {lat_ms:.2f} ms")
    # 结果
    print("\n[4/4] 计算最终结果...")
    results = {
        'IoU': np.mean(ious),
        'Dice': np.mean(dices),
        'F1': np.mean(f1s),
        'Precision': np.mean(precisions),
        'Recall': np.mean(recalls),
        'IoU_std': np.std(ious),
        'Dice_std': np.std(dices)
    }

    print("\n" + "=" * 80)
    print("测试结果 - UNeXt-Stripe (连续性增强 + 贝叶斯调优)")
    print("=" * 80)
    print(f"IoU:       {results['IoU']:.4f} ± {results['IoU_std']:.4f}")
    print(f"Dice:      {results['Dice']:.4f} ± {results['Dice_std']:.4f}")
    print(f"F1:        {results['F1']:.4f}")
    print(f"Precision: {results['Precision']:.4f}")
    print(f"Recall:    {results['Recall']:.4f}")
    print("=" * 80)

    # 保存结果
    results_path = os.path.join(cfg.save_dir, 'test_results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("UNeXt-Stripe 测试结果（贝叶斯调优版本）\n")
        f.write("=" * 60 + "\n\n")
        f.write("贝叶斯调优最佳参数:\n")
        f.write("  - batch_size: 8\n")
        f.write("  - learning_rate: 0.00459\n")
        f.write("  - loss_dice_weight: 1.570\n")
        f.write("  - loss_topo_weight: 0.785\n")
        f.write("  - loss_dir_weight: 0.605\n")
        f.write("  - loss_direction: vertical\n\n")
        f.write("=" * 60 + "\n")
        f.write(f"模型路径: {cfg.model_path}\n")
        f.write(f"测试样本数: {len(test_dataset)}\n")
        f.write(f"图像尺寸: {cfg.img_size}×{cfg.img_size}\n")
        f.write("=" * 60 + "\n\n")
        f.write("测试指标:\n")
        for k, v in results.items():
            f.write(f"  {k}: {v:.4f}\n")
    print(f"\n✓ 结果已保存到: {results_path}")

    # 保存每个图像的IoU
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

    # 检查模型文件是否存在
    if not os.path.exists(cfg.model_path):
        print(f"❌ 错误: 模型文件不存在 - {cfg.model_path}")
        print(f"\n请先运行训练脚本:")
        print(f"  python train_unext_stripe_continuity.py")
        print(f"\n训练完成后，最佳模型会保存到:")
        print(f"  {cfg.model_path}")
        return

    # 运行测试
    test(cfg)


if __name__ == '__main__':
    main()
