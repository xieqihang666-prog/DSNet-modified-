# Rolling-UNet 集成文档

## 概述

已成功将 Rolling-UNet 模型集成到 DSNet 项目中，用于汉锋激光条纹分割任务。

**来源**: `D:\github\Rolling-Unet-main`
**论文**: Rolling-Unet: Revitalizing MLP's Ability to Efficiently Extract and Integrate Features for Biomedical Image Segmentation

---

## 文件结构

```
DSNet-main/
├── models/
│   └── RollingUNet/
│       ├── __init__.py          # 模块导出
│       ├── rolling_unet.py      # Rolling-UNet 模型架构
│       └── losses.py            # BCEDiceLoss 损失函数
├── train_rolling_unet.py        # 训练脚本
├── test_rolling_unet.py         # 测试脚本
└── ROLLING_UNET_INTEGRATION.md  # 本文档
```

---

## 模型架构

### 1. Rolling-UNet 核心组件

#### DOR-MLP (Dual Orthogonal Row MLP)
- **Lo2 模块**: 核心特征提取模块
- **双路正交滚动**: 在行和列两个方向进行通道级滚动操作
- **深度可分离卷积**: 减少参数量，提升效率

#### Feature Incentive Block (FIB)
- **作用**: Patch embedding with activation
- **位置**: 连接 CNN 编码器和 Transformer 解码器
- **参数**: patch_size=3, stride=1

#### 模型变体
| 变体 | 通道数 | 参数量 | 适用场景 |
|------|--------|--------|----------|
| **Rolling_Unet_S** | [16, 32, 64, 128, 256] | ~1M | 轻量级任务 |
| **Rolling_Unet_M** | [32, 64, 128, 256, 512] | ~4M | 中等复杂度 |
| **Rolling_Unet_L** | [64, 128, 256, 512, 1024] | ~16M | 高精度要求 |

### 2. 网络结构

```
输入 (3×224×224)
    ↓
[Encoder: CNN]
    DoubleConv → Pool → DoubleConv → Pool → DoubleConv → Pool
    (16)         (32)         (64)
    ↓
[Transformer: FIB + Lo2Block]
    FIBlock1 (64→128) → Lo2Block → Pool
    ↓
[Bottleneck]
    FIBlock2 (128→256) → Lo2Block → FIBlock3 (256→128)
    ↓
[Decoder: Lo2 + CNN]
    Lo2Block → Upsample → D_DoubleConv → ... → final conv
    ↓
输出 (1×224×224)
```

---

## 训练配置

### 1. 损失函数

**BCEDiceLoss** (Rolling-UNet 原始配置):

```python
Loss = 0.5 * BCE + Dice
```

**与 UNeXt 对比**:
- **UNeXt**: 使用 `StripeContinuityLoss` (BCE + Dice + Topological + Directional)
- **Rolling-UNet**: 使用简单 `BCEDiceLoss` (0.5 * BCE + Dice)
- **设计理念**: Rolling-UNet 通过 DOR-MLP 隐式建模连续性，无需显式约束

### 2. 数据预处理

**与 UNeXt 保持一致**:
```python
# 归一化参数（汉锋数据集统计值）
mean = [0.105, 0.105, 0.105]
std = [0.203, 0.203, 0.203]

# 图像尺寸（贝叶斯调优最佳值）
img_size = 224×224
```

### 3. 数据增强（贝叶斯调优参数）

| 增强方法 | 参数 | 概率 |
|----------|------|------|
| **HorizontalFlip** | - | 0.342 |
| **VerticalFlip** | - | 0.013 |
| **Rotate** | limit=20 | 0.254 |
| **RandomBrightnessContrast** | brightness=0.282, contrast=0.150 | 0.205 |
| **GaussNoise** | var_limit=(10,20) | 0.064 |

### 4. 训练参数（贝叶斯调优）

```python
batch_size = 8
learning_rate = 0.00459
weight_decay = 2.61e-05
min_lr = 2.28e-08
num_epochs = 100

optimizer = AdamW
scheduler = CosineAnnealingLR
```

---

## 使用方法

### 1. 训练模型

```bash
python train_rolling_unet.py
```

**可配置选项** (`train_rolling_unet.py` 第 54-72 行):
```python
class Config:
    model_variant = 'S'  # 选择模型变体: 'S', 'M', 'L'
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.00459
    img_size = 224
```

**输出**:
```
checkpoints/rolling_unet/
├── best.pth      # 最佳模型（Dice 最高）
└── latest.pth    # 最新模型
```

### 2. 测试模型

```bash
python test_rolling_unet.py
```

**可配置选项** (`test_rolling_unet.py` 第 20-41 行):
```python
class TestConfig:
    model_variant = 'S'        # 与训练保持一致
    model_path = "./checkpoints/rolling_unet/best.pth"
    save_predictions = True    # 保存预测结果
    save_comparisons = True    # 保存对比图
```

**输出**:
```
results/rolling_unet/
├── predictions/       # 预测掩码
├── comparisons/       # 对比可视化图
├── differences/       # 差异图（TP/FP/FN）
├── test_results.txt   # 指标统计
└── iou_per_image.csv  # 每张图像的 IoU
```

### 3. 测试指标

```
IoU:       0.XXXX ± 0.XXXX
Dice:      0.XXXX ± 0.XXXX
F1:        0.XXXX
Precision: 0.XXXX
Recall:    0.XXXX
```

---

## 与 UNeXt 的对比

| 特性 | UNeXt-Stripe | Rolling-UNet |
|------|--------------|--------------|
| **核心模块** | Shifted MLP Block | DOR-MLP (Lo2) |
| **特征提取** | 移位操作 + MLP | 通道级滚动 + 双路MLP |
| **连续性建模** | 显式损失约束 (Topo+Dir) | 隐式结构建模 (DOR-MLP) |
| **损失函数** | StripeContinuityLoss | BCEDiceLoss |
| **参数量 (S)** | ~1.5M | ~1M |
| **编码器** | Transformer-based | CNN-based |
| **解码器** | Conv + Transformer blocks | Lo2 + CNN |

---

## 模型迁移说明

### 源代码改动

1. **依赖修改** (`rolling_unet.py` 第3行):
   ```python
   # 原始: from utils import *
   # 修改为: 直接导入需要的模块
   from timm.models.layers import DropPath, to_2tuple, trunc_normal_
   ```

2. **保持原架构**:
   - 完整保留 DOR-MLP、Lo2Block、FIB、DoubleConv 等模块
   - 不做任何结构修改，确保与原论文一致

3. **损失函数迁移**:
   - 保留原始 `BCEDiceLoss` 公式: `0.5 * BCE + Dice`
   - 不使用 DSNet 的连续性损失

### 数据集适配

- **数据加载**: 使用 `HanfengDataset`（与 UNeXt 一致）
- **预处理**: 相同的归一化参数和图像尺寸
- **增强策略**: 复用贝叶斯调优的最佳参数

---

## 依赖项

确保已安装以下依赖:

```bash
pip install torch torchvision
pip install timm              # 用于 DropPath, trunc_normal_
pip install albumentations    # 数据增强
pip install opencv-python     # 图像保存
pip install matplotlib        # 可视化
pip install tqdm              # 进度条
pip install numpy
```

---

## 注意事项

### 1. 模型变体选择

- **Rolling_Unet_S**: 适合快速实验和资源受限场景
- **Rolling_Unet_M**: 平衡精度和速度
- **Rolling_Unet_L**: 追求最高精度，需要更多显存

### 2. 显存要求

| 变体 | Batch Size=8 | Batch Size=16 |
|------|-------------|---------------|
| S    | ~2GB        | ~4GB          |
| M    | ~4GB        | ~8GB          |
| L    | ~8GB        | ~16GB         |

如果显存不足，可在 `Config` 中减小 `batch_size`。

### 3. 训练时间

- **S变体**: 约 2-3 小时 (100 epochs, GTX 1080Ti)
- **M变体**: 约 4-5 小时
- **L变体**: 约 8-10 小时

### 4. 性能预期

由于使用相同的数据集和预处理，Rolling-UNet 的性能应该与 UNeXt 相当或略有差异：
- **优势**: DOR-MLP 的全局建模能力可能对长条纹更友好
- **劣势**: 缺少显式连续性约束，可能在断裂区域表现稍差

建议训练后对比两个模型的结果，选择最适合任务的架构。

---

## 下一步建议

1. **训练模型**: 先从 `Rolling_Unet_S` 开始快速验证
2. **对比实验**: 与 UNeXt-Stripe 进行定量和定性对比
3. **消融实验**: 尝试添加连续性损失到 Rolling-UNet
4. **模型融合**: 考虑集成 UNeXt 和 Rolling-UNet 的预测结果

---

## 参考文献

```
@article{rolling-unet,
  title={Rolling-Unet: Revitalizing MLP's Ability to Efficiently Extract and
         Integrate Features for Biomedical Image Segmentation},
  author={...},
  journal={...},
  year={2024}
}
```

---

**集成完成时间**: 2025-01
**集成人员**: Claude Code
**项目**: DSNet - 激光条纹分割
