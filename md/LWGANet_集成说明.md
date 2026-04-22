# LWGANet-L2 模型集成到 DSNet 项目说明

## 📋 项目概述

本文档说明如何在 DSNet 项目中使用 LWGANet-L2 模型进行焊缝分割训练。

### 集成内容

- **模型**: UNetFormer_LWGANet_L2（来自 LWGANet 项目）
- **损失函数**: UnetFormerBinaryLoss（适配二分类任务）
- **数据预处理**: 使用 DSNet 项目的数据增强策略
- **数据集**: Hanfeng 焊缝数据集

---

## 📁 文件结构

```
DSNet-main/
├── train_lwganet_l2.py              # 主训练脚本
├── models/
│   └── LWGANet/
│       ├── __init__.py               # 模块初始化
│       └── lwganet_losses.py         # 适配的损失函数
└── checkpoints/
    └── lwganet_l2/                   # 模型权重保存目录（训练后生成）
```

---

## 🚀 快速开始

### 1. 环境准备

确保你已经安装了以下依赖：

```bash
# 基础依赖（DSNet 项目已有）
torch>=1.10.0
torchvision
albumentations
numpy
opencv-python
tqdm

# LWGANet 额外依赖
timm>=0.4.12
einops
mmcv-full
antialiased-cnns
```

如果缺少依赖，可以安装：

```bash
pip install timm einops mmcv-full antialiased-cnns
```

### 2. 下载预训练权重（可选但推荐）

下载 ImageNet 预训练的 LWGANet-L2 backbone：

- 下载地址: https://github.com/lwCVer/LWGANet/releases/download/weights/lwganet_l2_e296.pth
- 保存到: `D:\github\DSNet-main\pretrained\lwganet_l2_e296.pth`

然后修改 `train_lwganet_l2.py` 中的配置：

```python
class Config:
    # ...
    pretrained_backbone = "pretrained/lwganet_l2_e296.pth"  # 启用预训练权重
```

### 3. 训练模型

```bash
cd D:\github\DSNet-main
python train_lwganet_l2.py
```

---

## ⚙️ 配置说明

在 `train_lwganet_l2.py` 的 `Config` 类中可以调整以下参数：

### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_classes` | 1 | 类别数（二分类固定为1） |
| `decode_channels` | 64 | 解码器通道数 |
| `dropout` | 0.1 | Dropout 率 |
| `window_size` | 8 | 注意力窗口大小 |

### 训练超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `batch_size` | 4 | 批大小 |
| `num_epochs` | 100 | 训练轮数 |
| `learning_rate` | 1e-3 | 初始学习率 |
| `weight_decay` | 1e-4 | 权重衰减 |
| `img_size` | 224 | 输入图像尺寸 |
| `min_lr` | 1e-6 | 最小学习率 |

### 损失函数权重

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `loss_bce_weight` | 1.0 | BCE 损失权重 |
| `loss_dice_weight` | 1.0 | Dice 损失权重 |
| `loss_aux_weight` | 0.4 | 辅助输出损失权重 |

---

## 🔧 核心组件说明

### 1. UNetFormer_LWGANet_L2 模型

**来源**: `D:\github\LWGANet-main\segmentation\geoseg\models\UNetFormer_lwganet.py`

**特点**:
- 使用 LWGANet-L2 作为 backbone（encoder_channels = [96, 192, 384, 768]）
- 带全局-局部注意力机制的 Transformer decoder
- 训练时输出：(main_output, aux_output) - 主输出 + 辅助输出
- 推理时输出：main_output - 仅主输出

**参数量**: 约 **12.6M**

### 2. UnetFormerBinaryLoss 损失函数

**位置**: `models/LWGANet/lwganet_losses.py`

**设计思路**:
- 原始 UnetFormerLoss 是为多分类设计的（使用 SoftCrossEntropyLoss + DiceLoss）
- UnetFormerBinaryLoss 适配二分类任务（使用 BCEWithLogitsLoss + Dice Loss）
- 保留辅助输出的损失计算机制

**损失计算公式**:

```python
# 主损失
main_loss = bce_weight * BCE(main_output, label) + dice_weight * Dice(main_output, label)

# 辅助损失
aux_loss = bce_weight * BCE(aux_output, label) + dice_weight * Dice(aux_output, label)

# 总损失
total_loss = main_loss + aux_weight * aux_loss
```

### 3. 数据增强策略

**使用 DSNet 的数据增强配置**（来自 `train_unext_stripe_continuity.py`）：

```python
训练时:
  - Resize: 224×224
  - HorizontalFlip: p=0.37
  - VerticalFlip: p=0.06
  - Rotate: limit=20°, p=0.29
  - RandomBrightnessContrast: p=0.47
  - GaussNoise: var=(10,30), p=0.37
  - Normalize: mean=[0.105, 0.105, 0.105], std=[0.203, 0.203, 0.203]

验证时:
  - Resize: 224×224
  - Normalize: 同上
```

---

## 📊 模型对比

| 模型 | 参数量 | FLOPs | 来源 | 特点 |
|------|--------|-------|------|------|
| UNext_Stripe_Conv | ~1M | - | DSNet 项目 | 轻量级，带条纹连续性损失 |
| UNetFormer | 11.7M | 46.9G | LWGANet 项目 | ResNet18 backbone |
| **UNetFormer_LWGANet_L2** | **12.6M** | **50.3G** | LWGANet 项目 | **LWGANet-L2 backbone，性能更强** |

---

## 📈 预期性能

根据 LWGANet 论文在遥感数据集上的表现：

| 数据集 | UNetFormer | LWGANet L2 | 提升 |
|--------|-----------|-----------|------|
| LoveDA | 52.4 mIoU | **53.6 mIoU** | +1.2 |
| UAVid | 67.8 mIoU | **69.1 mIoU** | +1.3 |

在 Hanfeng 焊缝数据集上，预期 LWGANet-L2 也会有类似的性能提升。

---

## 🔍 关键差异对比

### 与原始 LWGANet 训练脚本的差异

| 特性 | 原始 LWGANet | DSNet 集成版 |
|------|--------------|--------------|
| **任务类型** | 多分类（7-8类） | 二分类（1类） |
| **训练框架** | PyTorch Lightning | PyTorch |
| **损失函数** | UnetFormerLoss (SoftCE + Dice) | UnetFormerBinaryLoss (BCE + Dice) |
| **数据增强** | LoveDA/UAVid 专用 | Hanfeng 焊缝数据集专用 |
| **标签格式** | (B, H, W) - long | (B, 1, H, W) - float |
| **ignore_index** | 255 | 无 |

### 与 DSNet 原始训练脚本的差异

| 特性 | DSNet (UNext_Stripe) | LWGANet-L2 集成版 |
|------|----------------------|-------------------|
| **模型** | UNext_Stripe_Conv | UNetFormer_LWGANet_L2 |
| **参数量** | ~1M | ~12.6M |
| **损失函数** | StripeContinuityLoss | UnetFormerBinaryLoss |
| **辅助输出** | 无 | 有（训练时） |
| **预训练** | 无 | 支持 ImageNet 预训练 backbone |

---

## 💡 使用建议

### 1. 选择合适的配置

- **内存不足时**: 减小 `batch_size` 到 2，或减小 `img_size` 到 192
- **追求精度**: 使用预训练 backbone，增大 `img_size` 到 256 或 512
- **快速实验**: 减少 `num_epochs` 到 50

### 2. 损失函数权重调整

如果训练不稳定或指标不理想，可以尝试调整：

```python
# 更重视 Dice Loss（适合类别不平衡）
loss_bce_weight = 0.5
loss_dice_weight = 1.5

# 减少辅助损失影响
loss_aux_weight = 0.2
```

### 3. 学习率调整

```python
# 如果使用预训练 backbone，可以使用较小的学习率
learning_rate = 5e-4

# 如果从头训练，可以使用稍大的学习率
learning_rate = 1e-3
```

### 4. 数据增强调整

如果数据集特征明显，可以增强数据增强强度：

```python
HorizontalFlip(p=0.5)  # 提高到 0.5
VerticalFlip(p=0.5)    # 提高到 0.5
Rotate(limit=30, p=0.5)  # 增大旋转角度
```

---

## 🐛 常见问题

### Q1: 训练时显存不足

**解决方案**:
```python
# 方案1: 减小 batch_size
batch_size = 2  # 从 4 减到 2

# 方案2: 减小图像尺寸
img_size = 192  # 从 224 减到 192

# 方案3: 使用梯度累积（需修改训练代码）
accumulation_steps = 2
```

### Q2: 找不到 LWGANet 模块

**错误信息**: `ModuleNotFoundError: No module named 'geoseg'`

**解决方案**:
检查 `train_lwganet_l2.py` 中的路径是否正确：
```python
sys.path.insert(0, r"D:\github\LWGANet-main\segmentation")
```

### Q3: 训练速度慢

**优化方案**:
```python
# 1. 增加 num_workers（如果内存充足）
num_workers = 4

# 2. 启用 cudnn benchmark
torch.backends.cudnn.benchmark = True

# 3. 使用混合精度训练（需修改训练代码）
from torch.cuda.amp import autocast, GradScaler
```

### Q4: 模型不收敛

**检查清单**:
1. 数据是否正确加载（检查 mask 值域是否为 [0, 1]）
2. 学习率是否过大（尝试降低到 5e-4）
3. 损失函数权重是否合理
4. 是否使用了预训练权重

---

## 📝 完整训练示例

```python
# train_lwganet_l2.py 配置示例

class Config:
    # 基础配置
    seed = 42
    data_root = r"D:\github\DSNet-main\data\hanfeng"

    # 模型配置
    num_classes = 1
    decode_channels = 64
    dropout = 0.1
    window_size = 8

    # 训练配置
    batch_size = 4           # 根据显存调整
    num_epochs = 100
    learning_rate = 1e-3
    weight_decay = 1e-4
    img_size = 224

    # 损失权重
    loss_bce_weight = 1.0
    loss_dice_weight = 1.0
    loss_aux_weight = 0.4

    # 预训练权重（推荐使用）
    pretrained_backbone = "pretrained/lwganet_l2_e296.pth"
```

**运行训练**:
```bash
python train_lwganet_l2.py
```

**预期输出**:
```
================================================================================
UNetFormer_LWGANet_L2 训练 - DSNet 集成版本
================================================================================
模型: UNetFormer_LWGANet_L2
数据集: Hanfeng (二分类)
图像尺寸: 224x224
Batch Size: 4
学习率: 0.001
训练轮数: 100
================================================================================
训练集: 800 样本
验证集: 200 样本
模型参数量: 12.60M (可训练: 12.60M)

损失函数: UnetFormerBinaryLoss
  - BCE 权重: 1.0
  - Dice 权重: 1.0
  - 辅助损失权重: 0.4

================================================================================
开始训练...
================================================================================
Epoch 1/100 [Train]: 100%|██████████| 200/200 [01:30<00:00, loss=0.3245, Dice=0.7823]
Epoch 1/100 [Val]: 100%|██████████| 50/50 [00:15<00:00, loss=0.2876, Dice=0.8156]

[Epoch 1/100] LR: 0.001000
[Train] Loss: 0.3245 | Dice: 0.7823 | IoU: 0.6892 | F1: 0.7912
[Val]   Loss: 0.2876 | Dice: 0.8156 | IoU: 0.7234 | F1: 0.8245
★ 保存最佳模型, Dice: 0.8156
--------------------------------------------------------------------------------
...
```

---

## 📚 参考资料

1. **LWGANet 论文**: [论文链接]
2. **LWGANet GitHub**: https://github.com/lwCVer/LWGANet
3. **预训练权重**: https://github.com/lwCVer/LWGANet/releases
4. **DSNet 项目**: 本地路径 `D:\github\DSNet-main`

---

## 🎯 总结

### 优势

✅ 使用强大的 LWGANet-L2 backbone
✅ 完全兼容 DSNet 的数据预处理
✅ 保留 UNetFormer 的辅助输出机制
✅ 支持 ImageNet 预训练 backbone
✅ 适配二分类焊缝分割任务

### 适用场景

- 需要高精度的焊缝分割
- 有足够的训练资源（显存 > 8GB）
- 希望使用预训练模型迁移学习
- 对模型大小不敏感

### 不适用场景

- 显存受限（< 4GB）
- 需要实时推理
- 优先考虑模型大小

---

**如有问题，请参考本文档或查看代码注释！** 🚀
