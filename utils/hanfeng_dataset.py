"""
Hanfeng数据集加载器
专门为 D:\github\DSNet-main\data\hanfeng 数据集设计

数据集结构:
hanfeng/
├── images/          # 原始图像
├── masks/           # 掩码标注（或 annotations_Hui/）
└── Hui_txt/         # 数据集划分文件
    ├── train.txt
    ├── val.txt
    └── test.txt

txt文件格式:
./images/1.png ./masks/1.png
./images/2.png ./masks/2.png
...
"""

import os
import cv2
import numpy as np
import torch
import torch.utils.data


class HanfengDataset(torch.utils.data.Dataset):
    """
    Hanfeng焊缝数据集加载器

    为什么单独创建这个类:
    1. 数据集使用txt文件划分train/val/test，而不是目录结构
    2. 需要解析txt文件中的路径信息
    3. 可以灵活处理路径不匹配问题（annotations_Hui vs masks）

    参数:
        data_root (str): 数据集根目录，例如 "D:/github/DSNet-main/data/hanfeng"
        mode (str): 数据集模式，'train', 'val', 或 'test'
        transform (callable, optional): Albumentations数据增强pipeline
        auto_fix_path (bool): 是否自动修正txt中的路径（annotations_Hui→masks）
    """

    def __init__(self, data_root, mode='train', transform=None, auto_fix_path=True):
        """
        初始化数据集

        为什么这样设计参数:
        - data_root: 统一管理数据根目录，方便切换数据集
        - mode: 支持train/val/test三种模式
        - transform: 数据增强（训练时用强增强，验证时用弱增强）
        - auto_fix_path: 自动处理路径不匹配问题
        """
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.auto_fix_path = auto_fix_path

        # txt文件路径
        # 为什么这样拼接: txt文件在 Hui_txt 子目录下，文件名为 mode.txt
        txt_file = os.path.join(data_root, 'Hui_txt', f'{mode}.txt')

        # 检查文件是否存在
        if not os.path.exists(txt_file):
            raise FileNotFoundError(
                f"找不到数据集划分文件: {txt_file}\n"
                f"请确保 {data_root}/Hui_txt/{mode}.txt 存在"
            )

        # 解析txt文件，获取图像和掩码路径
        # 为什么单独用一个函数: 代码更清晰，便于调试
        self.samples = self._parse_txt_file(txt_file)

        print(f"[{mode.upper()}] 加载了 {len(self.samples)} 个样本")

    def _parse_txt_file(self, txt_file):
        """
        解析txt文件，提取图像和掩码路径

        为什么需要这个函数:
        1. txt文件格式: "./images/1.png ./annotations_Hui/1.png"
        2. 需要解析成绝对路径
        3. 处理路径不匹配问题（annotations_Hui可能实际是masks）

        返回:
            list: [(img_path, mask_path), ...] 元组列表
        """
        samples = []

        with open(txt_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()

                # 跳过空行
                if not line:
                    continue

                # 分割路径（空格分隔）
                # 为什么这样分割: txt格式是 "img_path mask_path"
                parts = line.split()

                if len(parts) != 2:
                    print(f"警告: 第{line_num}行格式错误，跳过: {line}")
                    continue

                img_rel_path, mask_rel_path = parts

                # 转换相对路径为绝对路径
                # 为什么使用data_root: txt中是相对路径（./images/...）
                # 需要拼接成绝对路径才能读取
                img_path = os.path.join(self.data_root, img_rel_path.lstrip('./'))
                mask_path = os.path.join(self.data_root, mask_rel_path.lstrip('./'))

                # 自动修正路径（annotations_Hui → mask 或 masks）
                # 为什么需要这个: txt文件中可能写的是annotations_Hui，但实际目录是mask或masks
                if self.auto_fix_path:
                    if 'annotations_Hui' in mask_path and not os.path.exists(mask_path):
                        # 尝试替换为 mask（不带s）或 masks（带s）
                        tried_paths = []
                        for replacement in ['mask', 'masks']:
                            mask_path_fixed = mask_path.replace('annotations_Hui', replacement)
                            tried_paths.append(mask_path_fixed)
                            if os.path.exists(mask_path_fixed):
                                mask_path = mask_path_fixed
                                break
                        else:
                            # 都不存在，给出详细错误信息
                            print(f"警告: 找不到掩码文件:\n"
                                  f"  原路径: {mask_path}\n"
                                  f"  尝试路径: {', '.join(tried_paths)}")

                # 验证文件存在性
                # 为什么在这里检查: 尽早发现问题，避免训练时才报错
                if not os.path.exists(img_path):
                    print(f"警告: 图像不存在，跳过: {img_path}")
                    continue

                if not os.path.exists(mask_path):
                    print(f"警告: 掩码不存在，跳过: {mask_path}")
                    continue

                samples.append((img_path, mask_path))

        if len(samples) == 0:
            raise ValueError(f"没有找到有效样本！请检查txt文件和数据路径")

        return samples

    def __len__(self):
        """
        返回数据集大小

        为什么需要这个: PyTorch的DataLoader需要知道数据集长度
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        获取一个样本

        为什么这样设计:
        1. 读取图像和掩码
        2. 应用数据增强（如果有）
        3. 转换为tensor格式
        4. 归一化掩码（0-255 → 0-1）

        参数:
            idx (int): 样本索引

        返回:
            tuple: (image, mask, meta)
                - image: torch.Tensor, shape (C, H, W) 或 (H, W, C) 取决于transform
                - mask: torch.Tensor, shape (H, W, 1)
                - meta: dict, 包含样本元信息
        """
        # 获取路径
        img_path, mask_path = self.samples[idx]

        # 读取图像（BGR格式）
        # 为什么用cv2.imread: 与项目其他部分保持一致，且速度快
        img = cv2.imread(img_path)

        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")

        # 读取掩码（灰度图）
        # 为什么用IMREAD_GRAYSCALE: 掩码是单通道的二值图
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"无法读取掩码: {mask_path}")

        # 为掩码添加通道维度 (H, W) → (H, W, 1)
        # 为什么这样做: Albumentations需要mask有channel维度
        mask = mask[..., None]

        # 应用数据增强
        # 为什么要同步增强: 图像和掩码的变换必须一致（如旋转、翻转）
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # 转换为float32
        # 为什么转float: PyTorch默认使用float32进行计算
          # 转成 tensor（如果还不是的话）
        img = torch.from_numpy(img) if isinstance(img, np.ndarray) else img
        mask = torch.from_numpy(mask) if isinstance(mask, np.ndarray) else mask

        img = img.float()
        mask = mask.float()

        # 归一化掩码：0-255 → 0-1
        # 为什么除以255: 标准化到[0,1]区间，便于计算loss
        # mask = mask / 255.0

        # 提取文件名作为ID
        # 为什么需要meta: 方便调试和结果可视化时知道是哪张图
        img_id = os.path.splitext(os.path.basename(img_path))[0]

        return img, mask, {'img_id': img_id, 'img_path': img_path, 'mask_path': mask_path}


# ==================== 测试代码 ====================
if __name__ == '__main__':
    """
    测试数据集加载是否正常

    运行方式:
        python utils/hanfeng_dataset.py
    """
    import matplotlib.pyplot as plt

    # 数据集路径
    data_root = r"D:\github\DSNet-main\data\hanfeng"

    print("=" * 80)
    print("测试 HanfengDataset")
    print("=" * 80)

    # 创建数据集（不使用transform，方便查看原始数据）
    try:
        train_dataset = HanfengDataset(data_root, mode='trainval', auto_fix_path=True)
        print(f"✓ 训练集加载成功: {len(train_dataset)} 个样本")

        # 加载第一个样本
        img, mask, meta = train_dataset[0]
        print(f"\n样本信息:")
        print(f"  ID: {meta['img_id']}")
        print(f"  图像形状: {img.shape}")
        print(f"  掩码形状: {mask.shape}")
        print(f"  图像值范围: [{img.min():.2f}, {img.max():.2f}]")
        print(f"  掩码值范围: [{mask.min():.2f}, {mask.max():.2f}]")

        # 可视化
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 图像（BGR转RGB）
        if img.shape[2] == 3:  # 如果是(H,W,C)格式
            img_show = cv2.cvtColor(img.numpy().astype('uint8'), cv2.COLOR_BGR2RGB)
        else:
            img_show = img.numpy()

        axes[0].imshow(img_show)
        axes[0].set_title(f'Image: {meta["img_id"]}')
        axes[0].axis('off')

        # 掩码
        axes[1].imshow(mask.squeeze().numpy(), cmap='gray')
        axes[1].set_title('Mask')
        axes[1].axis('off')

        # 叠加显示
        overlay = img_show.copy()
        mask_bool = mask.squeeze().numpy() > 0.5
        overlay[mask_bool] = [255, 0, 0]  # 红色
        blended = cv2.addWeighted(img_show, 0.7, overlay, 0.3, 0)

        axes[2].imshow(blended)
        axes[2].set_title('Overlay')
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig('hanfeng_dataset_test.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ 可视化已保存到: hanfeng_dataset_test.png")

    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
