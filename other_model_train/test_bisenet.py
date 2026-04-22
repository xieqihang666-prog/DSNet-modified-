"""
BiSeNetV1 测试脚本 - Hanfeng 焊缝数据集
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from models.Bisenet.bisenetv1 import BiSeNetV1
from utils.hanfeng_dataset import HanfengDataset
from utils.losses import BCEDiceLoss
from metrics.metrics import cal_metric

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


class TestConfig:
    data_root = r"D:\github\DSNet-main\data\hanfeng"
    test_mode = "test"

    num_classes = 1
    img_size = 512

    model_path = "./checkpoints/bisenet/best.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    num_workers = 0

    save_dir = "./results/bisenet"


def get_test_transforms(img_size=512):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203], max_pixel_value=255.0),
        ToTensorV2()
    ])


def load_model(cfg):
    criterion = BCEDiceLoss()
    model = BiSeNetV1(n_classes=cfg.num_classes, criterion=criterion, aux_mode='eval').to(cfg.device)
    checkpoint = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载模型: {cfg.model_path}")
    return model


@torch.no_grad()
def test(cfg):
    os.makedirs(cfg.save_dir, exist_ok=True)

    print("=" * 80)
    print("BiSeNetV1 模型测试")
    print("=" * 80)

    model = load_model(cfg)
    model.eval()

    test_dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_test_transforms(cfg.img_size))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    ious, dices, f1s, precisions, recalls = [], [], [], [], []

    for images, masks, meta in tqdm(test_loader, desc='Testing'):
        images = images.to(cfg.device)
        masks = masks.to(cfg.device).permute(0, 3, 1, 2)

        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        iou, dice, f1 = cal_metric(outputs, masks)

        pred = (torch.sigmoid(outputs) > 0.5).float()
        pred_flat, mask_flat = pred.view(-1), masks.view(-1)
        tp = (pred_flat * mask_flat).sum()
        fp = (pred_flat * (1 - mask_flat)).sum()
        fn = ((1 - pred_flat) * mask_flat).sum()

        ious.append(iou); dices.append(dice); f1s.append(f1)
        precisions.append((tp / (tp + fp + 1e-8)).item())
        recalls.append((tp / (tp + fn + 1e-8)).item())

    results = {
        'IoU': np.mean(ious), 'Dice': np.mean(dices), 'F1': np.mean(f1s),
        'Precision': np.mean(precisions), 'Recall': np.mean(recalls)
    }

    print("\n测试结果")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    with open(os.path.join(cfg.save_dir, 'test_results.txt'), 'w') as f:
        for k, v in results.items():
            f.write(f"{k}: {v:.4f}\n")

    return results


def main():
    cfg = TestConfig()
    if not os.path.exists(cfg.model_path):
        print(f"错误: 模型文件不存在 - {cfg.model_path}")
        return
    test(cfg)


if __name__ == '__main__':
    main()
