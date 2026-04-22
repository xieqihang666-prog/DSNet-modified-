import os

import cv2
import numpy as np
import torch
import torch.utils.data
import random

from albumentations import Compose, Resize
class DriveDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, mask_dir, img_ext, mask_ext, transform=None, mode="training"):
        # 修正1：图像在 mode/images 子目录下
        self.img_dir = os.path.join(img_dir, mode, "images")
        # 修正2：mask在 mode/1st_manual 子目录下
        self.mask_dir = os.path.join(mask_dir, mode, "1st_manual")
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.transform = transform
        img_files = os.listdir(self.img_dir)
        # 保存完整的图像文件名（不含扩展名）
        self.img_ids = [os.path.splitext(f)[0] for f in img_files if f.endswith(img_ext)]

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]  # 例如: "21_training"
        # 修正3：从 "21_training" 提取数字前缀 "21"，用于匹配mask文件 "21_manual1.gif"
        num_prefix = img_id.split('_')[0]  # 提取 "21"

        img_path = os.path.join(self.img_dir, img_id + self.img_ext)
        mask_path = os.path.join(self.mask_dir, num_prefix + self.mask_ext)

        img = cv2.imread(img_path)
        mask = []
        mask.append(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)[..., None])
        mask = np.dstack(mask)
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        # 修正4：numpy数组需要先转换为tensor，再转float
        # 转换为float32
        # 为什么转float: PyTorch默认使用float32进行计算
          # 转成 tensor（如果还不是的话）
        img = torch.from_numpy(img) if isinstance(img, np.ndarray) else img
        mask = torch.from_numpy(mask) if isinstance(mask, np.ndarray) else mask

        img = img.float()
        mask = mask.float()
        mask = mask / 255.0
        return img, mask, {'img_id': img_id, 'img_path': img_path, 'mask_path': mask_path}
    
if __name__ == '__main__':
    train_dataset = DriveDataset(img_dir="D:\\Data\\DRIVE",
                            mask_dir='D:\\Data\\DRIVE',img_ext='.tif',mask_ext='_manual1.gif',mode='training')
    print(f"✓ 训练集加载成功: {len(train_dataset)} 个样本")
    img, mask, meta = train_dataset[0]
    print(f"\n样本信息:")
    print(f"  ID: {meta}")
    print(f"  图像形状: {img.shape}")
    print(f"  掩码形状: {mask.shape}")
    print(f"  图像值范围: [{img.min():.2f}, {img.max():.2f}]")
    print(f"  掩码值范围: [{mask.min():.2f}, {mask.max():.2f}]")