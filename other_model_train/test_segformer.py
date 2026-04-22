"""
SegFormer 测试脚本 - Hanfeng 焊缝数据集
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2

from models.Segformer.segformer import SegFormer
from utils.hanfeng_dataset import HanfengDataset
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "testval"

    num_classes = 1
    phi = 'b0'
    img_size = 224

    model_path = "./checkpoints/segformer/best.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    num_workers = 0

    save_dir = "./results/segformer"


def get_test_transforms(img_size=512):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
        ToTensorV2()
    ])


def load_model(cfg):
    model = SegFormer(num_classes=cfg.num_classes, phi=cfg.phi, pretrained=False).to(cfg.device)
    checkpoint = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载模型: {cfg.model_path}")
    return model


@torch.no_grad()
def test(cfg):
    # 创建保存目录
    os.makedirs(cfg.save_dir, exist_ok=True)
    pred_dir = os.path.join(cfg.save_dir, 'predictions')
    diff_dir = os.path.join(cfg.save_dir, 'differences')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(diff_dir, exist_ok=True)

    print("=" * 80)
    print("SegFormer 模型测试")
    print("=" * 80)

    model = load_model(cfg)
    model.eval()

    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    ious, dices, f1s, precisions, recalls = [], [], [], [], []
    iou_records = []  # 记录每个图像的IoU

    for images, masks, meta in tqdm(test_loader, desc='Testing'):
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)

        outputs = model(images)
        iou, dice, f1 = cal_metric(outputs, masks)

        pred = (torch.sigmoid(outputs) > 0.5).float()
        pred_flat, mask_flat = pred.view(-1), masks.view(-1)
        tp = (pred_flat * mask_flat).sum()
        fp = (pred_flat * (1 - mask_flat)).sum()
        fn = ((1 - pred_flat) * mask_flat).sum()

        ious.append(iou); dices.append(dice); f1s.append(f1)
        precisions.append((tp / (tp + fp + 1e-8)).item())
        recalls.append((tp / (tp + fn + 1e-8)).item())

        # 保存预测图像、差异图像和记录IoU
        for i in range(images.shape[0]):
            # 获取图像名称
            img_name = os.path.basename(meta['img_path'][i])
            base_name = os.path.splitext(img_name)[0]

            # 保存预测图像
            pred_np = pred[i, 0].cpu().numpy()  # [H, W]
            pred_img = (pred_np * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(pred_dir, f"{base_name}_pred.png"), pred_img)

            # 保存差异图像
            mask_np = masks[i, 0].cpu().numpy()  # [H, W]
            # 创建彩色差异图：绿色(TP)、红色(FP)、蓝色(FN)、黑色(TN)
            diff_img = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
            # TP: 预测正确的正样本 - 绿色
            diff_img[(pred_np == 1) & (mask_np == 1)] = [0, 255, 0]
            # FP: 预测错误的正样本 - 红色
            diff_img[(pred_np == 1) & (mask_np == 0)] = [0, 0, 255]
            # FN: 预测错误的负样本 - 蓝色
            diff_img[(pred_np == 0) & (mask_np == 1)] = [255, 0, 0]
            # TN: 预测正确的负样本 - 黑色（默认）

            cv2.imwrite(os.path.join(diff_dir, f"{base_name}_diff.png"), diff_img)

            # 记录每个图像的IoU
            iou_records.append(f"{base_name},{iou:.4f}\n")

    results = {
        'IoU': np.mean(ious), 'Dice': np.mean(dices), 'F1': np.mean(f1s),
        'Precision': np.mean(precisions), 'Recall': np.mean(recalls)
    }

    print("\n测试结果")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    # 保存总体测试结果
    with open(os.path.join(cfg.save_dir, 'test_results.txt'), 'w') as f:
        for k, v in results.items():
            f.write(f"{k}: {v:.4f}\n")

    # 保存每个图像的IoU
    with open(os.path.join(cfg.save_dir, 'iou_per_image.csv'), 'w') as f:
        f.write("Image,IoU\n")
        f.writelines(iou_records)

    print(f"\n预测图像已保存到: {pred_dir}")
    print(f"差异图像已保存到: {diff_dir}")
    print(f"每个图像的IoU已保存到: {os.path.join(cfg.save_dir, 'iou_per_image.csv')}")

    return results


def main():
    cfg = TestConfig()
    if not os.path.exists(cfg.model_path):
        print(f"错误: 模型文件不存在 - {cfg.model_path}")
        return
    test(cfg)


if __name__ == '__main__':
    main()
