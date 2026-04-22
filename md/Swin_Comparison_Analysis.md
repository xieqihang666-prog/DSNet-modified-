# Swin Transformer 训练脚本对比分析

## 📌 概述

本文档对比分析 **DSNet 项目的 train_swin.py** 与 **原始 Swin-Transformer-Semantic-Segmentation** 项目的关键差异，重点分析损失函数和网络架构的不同。

---

## 一、损失函数对比

### 1.1 DSNet 项目 (train_swin.py)

**使用的损失函数**：`BCEDiceLoss`（自定义组合损失）

**位置**：`D:\github\DSNet-main\utils\losses.py:10-25`

```python
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        # BCE损失
        bce = F.binary_cross_entropy_with_logits(input, target)

        # Dice损失
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num

        # 组合损失（等权重）
        return bce + dice
```

**核心特点**：
- ✅ **二分类任务专用**：针对二值分割（焊缝检测）优化
- ✅ **双重监督**：
  - **BCE**：逐像素分类损失，关注每个像素的正确性
  - **Dice**：区域重叠损失，关注分割区域的整体质量
- ✅ **不平衡友好**：Dice损失对类别不平衡不敏感，适合焊缝这种小目标分割

**数学公式**：
```
L_total = L_bce + L_dice

L_bce = -[y·log(σ(p)) + (1-y)·log(1-σ(p))]

L_dice = 1 - (2·|X∩Y| + ε) / (|X| + |Y| + ε)
```

---

### 1.2 原始 Swin Transformer 项目

**使用的损失函数**：`CrossEntropyLoss`（标准分类损失）

**位置**：
- 配置：`Swin-Transformer-Semantic-Segmentation-main\configs\_base_\models\upernet_swin.py:32-33`
- 实现：`mmseg\models\losses\cross_entropy_loss.py`

```python
# 配置文件
loss_decode=dict(
    type='CrossEntropyLoss',
    use_sigmoid=False,  # 使用 softmax（多分类）
    loss_weight=1.0
)

# 实际调用
loss = F.cross_entropy(
    pred,           # 模型输出 logits
    label,          # 标签（类别索引）
    weight=class_weight,
    reduction='none',
    ignore_index=ignore_index
)
```

**核心特点**：
- ✅ **多分类任务**：适用于 150 类（ADE20K）、19 类（Cityscapes）等多类分割
- ✅ **标准监督**：基于 softmax 的交叉熵，每个像素从 N 个类别中选一个
- ✅ **辅助损失**：额外的 FCN 辅助头（权重 0.4）进行深度监督

**数学公式**：
```
L_ce = -Σ y_i · log(softmax(p_i))

其中 y_i 是 one-hot 编码的真值
```

---

### 1.3 损失函数差异总结

| 对比项 | DSNet (BCEDiceLoss) | 原始 Swin (CrossEntropyLoss) |
|--------|---------------------|------------------------------|
| **适用任务** | 二分类分割 | 多分类分割 |
| **激活函数** | Sigmoid | Softmax |
| **损失组成** | BCE + Dice（双重） | 单一交叉熵 |
| **类别不平衡** | Dice 损失天然鲁棒 | 需要类别权重调整 |
| **优化目标** | 像素准确性 + 区域质量 | 像素分类准确性 |
| **边界敏感性** | Dice 对边界更敏感 | CE 对所有像素等权 |
| **代码依赖** | PyTorch 原生实现 | MMSegmentation 框架 |

**❌ 结论**：**DSNet 没有使用原始 Swin Transformer 的损失函数**，而是根据二分类任务特点自定义了 BCEDiceLoss。

---

## 二、网络架构对比

### 2.1 DSNet 项目 (SwinUNet)

**架构类型**：**对称 U-Net 结构**

**位置**：`D:\github\DSNet-main\models\SwinTransformer\swin_unet.py:150-290`

**核心设计**：

```
输入图像 (224×224×3)
    ↓
[Patch Embed] - 4×4 patch, 96 维
    ↓
┌─────────────────────────────────────────────┐
│         编码器 (Encoder)                     │
├─────────────────────────────────────────────┤
│ Layer 1: [Swin Block × 2] → 96 通道  ──┐   │
│          ↓ Patch Merge (×1/2)          │   │
│ Layer 2: [Swin Block × 2] → 192 通道 ──┼─┐ │
│          ↓ Patch Merge (×1/4)          │ │ │
│ Layer 3: [Swin Block × 2] → 384 通道 ──┼─┼┐│
│          ↓ Patch Merge (×1/8)          │ ││││
│ Layer 4: [Swin Block × 2] → 768 通道   │ ││││
└────────────────┬────────────────────────┘ ││││
                 │                           ││││
┌────────────────┴────────────────────────┐ ││││
│         解码器 (Decoder)                 │ ││││
├─────────────────────────────────────────┤ ││││
│ LayerUp 1: [Swin Block × 2] → 384 ← Concat┘││
│            ↑ Patch Expand (×2)             ││
│ LayerUp 2: [Swin Block × 2] → 192 ← Concat─┘│
│            ↑ Patch Expand (×4)              │
│ LayerUp 3: [Swin Block × 2] → 96  ← Concat──┘
│            ↑ Final Expand (×16)             │
└────────────────┬────────────────────────────┘
                 ↓
输出分割图 (224×224×1)
```

**关键组件**：

1. **编码器**：4 个阶段，逐步降采样
   ```python
   depths = [2, 2, 2, 2]  # Tiny 版本
   num_heads = [3, 6, 12, 24]
   embed_dim = 96
   ```

2. **解码器**：3 个上采样阶段
   - `PatchExpanding`：通过 Linear 层将特征维度扩展 2 倍
   - 每层与编码器对应层进行 **跳跃连接**（Skip Connection）

3. **跳跃连接融合**：
   ```python
   # 拼接编码器特征
   x = torch.cat([x_decoder, x_encoder], dim=-1)  # 通道维度拼接
   # 通过线性层降维
   x = self.concat_back_dim[idx](x)  # 2C → C
   ```

4. **最终输出**：
   ```python
   FinalPatchExpanding: 96 维 → 4×4×96 → 224×224×96 → 1×1 Conv → 1 通道
   ```

**参数量**（Tiny 版本）：
```python
model = create_swin_tiny(num_classes=1, img_size=224)
# 总参数: ~27.5M
```

---

### 2.2 原始 Swin Transformer 项目

**架构类型**：**非对称 UPerNet 结构**

**位置**：`Swin-Transformer-Semantic-Segmentation-main\configs\_base_\models\upernet_swin.py`

**核心设计**：

```
输入图像 (512×512×3)
    ↓
┌─────────────────────────────────────────────┐
│  Backbone: Swin Transformer (只有编码器)     │
├─────────────────────────────────────────────┤
│ Stage 0: [Swin Block × 2] → 96 通道  (1/4)  │
│ Stage 1: [Swin Block × 2] → 192 通道 (1/8)  │
│ Stage 2: [Swin Block × 6] → 384 通道 (1/16) │
│ Stage 3: [Swin Block × 2] → 768 通道 (1/32) │
└─────────────┬───────────────────────────────┘
              ↓ 多尺度特征 [96, 192, 384, 768]
┌─────────────┴───────────────────────────────┐
│  Decode Head: UPerHead                      │
├─────────────────────────────────────────────┤
│ 1. PSP模块: 多尺度池化 (1×1, 2×2, 3×3, 6×6) │
│    - 对 768 维特征进行金字塔池化              │
│                                              │
│ 2. FPN融合: 自顶向下特征融合                 │
│    - 768 → 512 → 512 → 512                  │
│    - 横向连接 + 上采样                       │
│                                              │
│ 3. 分类头: 512 维 → 512 维 → 150 类          │
└──────────────┬──────────────────────────────┘
               ↓
┌──────────────┴──────────────────────────────┐
│  Auxiliary Head: FCN Head (辅助监督)         │
├─────────────────────────────────────────────┤
│ 从 Stage 2 (384 维) 直接监督                 │
│ 384 维 → 256 维 → 150 类                     │
│ 损失权重: 0.4                                │
└─────────────────────────────────────────────┘
```

**关键组件**：

1. **Backbone（Swin Transformer）**：
   ```python
   depths = [2, 2, 6, 2]  # Tiny 版本
   out_indices = (0, 1, 2, 3)  # 输出 4 个尺度的特征
   ```

2. **UPerHead 解码器**：
   - **PSP 模块**：金字塔池化 + 1×1 卷积（通道: 768 → 512）
   - **FPN 路径**：自顶向下融合 4 个尺度特征
   - **分类器**：Conv-BN-ReLU-Dropout-Conv

3. **辅助头（Auxiliary Head）**：
   - 从 Stage 2 的特征直接监督
   - 提供中间层梯度，加速收敛

**参数配置**：
```python
# 解码器
decode_head=dict(
    type='UPerHead',
    in_channels=[96, 192, 384, 768],
    channels=512,  # 解码器通道数
    num_classes=150
)

# 辅助头
auxiliary_head=dict(
    type='FCNHead',
    in_channels=384,
    channels=256,
    num_classes=150
)
```

---

### 2.3 架构差异总结

| 对比项 | DSNet SwinUNet | 原始 Swin (UPerNet) |
|--------|---------------|---------------------|
| **整体结构** | 对称 U-Net | 非对称（Backbone + Head） |
| **编码器深度** | [2,2,2,2] | [2,2,6,2]（更深） |
| **解码器类型** | Swin Block 解码器 | UPerHead（PSP + FPN） |
| **跳跃连接** | 每层都有（4个） | 通过 FPN 横向连接 |
| **上采样方式** | PatchExpanding（线性层） | 双线性插值 + 卷积 |
| **多尺度融合** | 逐层拼接 | PSP 金字塔池化 + FPN |
| **辅助监督** | 无 | 有（FCN Head，权重0.4） |
| **输出分辨率** | 与输入相同（224×224） | 与输入相同（512×512） |
| **参数量** | ~27.5M (Tiny) | ~60M (Tiny + UPerHead) |
| **设计哲学** | **对称重建** | **语义金字塔** |

**关键区别**：

1. **解码器设计**：
   - **SwinUNet**：使用 Swin Transformer Block 作为解码器，保持编码-解码对称性
   - **UPerNet**：使用传统 CNN 解码头（PSP + FPN），不对称设计

2. **特征融合**：
   - **SwinUNet**：直接拼接（Concat）+ 线性层降维
   - **UPerNet**：通过 FPN 自顶向下融合，每层相加（Add）

3. **上采样**：
   - **SwinUNet**：`PatchExpanding`（通过 Linear 扩展维度，再重排形状）
   - **UPerNet**：双线性插值（`F.interpolate`）+ 卷积

**❌ 结论**：**DSNet 的 SwinUNet 架构与原始 Swin Transformer 的 UPerNet 完全不同**，前者是对称 U-Net，后者是非对称金字塔结构。

---

## 三、训练配置对比

### 3.1 DSNet 项目

```python
# 超参数
batch_size = 4
num_epochs = 150
learning_rate = 1e-3
weight_decay = 1e-4
img_size = 224

# 优化器
optimizer = AdamW(lr=1e-3, weight_decay=1e-4)
scheduler = CosineAnnealingLR(T_max=150, eta_min=1e-6)

# 数据增强
HorizontalFlip(p=0.5)
VerticalFlip(p=0.3)
Rotate(limit=15, p=0.3)
RandomBrightnessContrast(p=0.3)
GaussNoise(p=0.2)
```

### 3.2 原始 Swin Transformer

```python
# 超参数
batch_size = 2 × 8 GPUs = 16
num_iters = 160k
learning_rate = 6e-5
weight_decay = 0.01
img_size = 512

# 优化器
optimizer = AdamW(
    lr=6e-5,
    weight_decay=0.01,
    # 位置编码和 LayerNorm 不衰减
    paramwise_cfg=dict(
        absolute_pos_embed={'decay_mult': 0.},
        relative_position_bias_table={'decay_mult': 0.},
        norm={'decay_mult': 0.}
    )
)

# 学习率策略
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,
    power=1.0
)
```

**关键差异**：
- **学习率**：DSNet 使用 1e-3（高），原始用 6e-5（低）
- **训练方式**：DSNet 按 epoch，原始按 iteration
- **权重衰减**：DSNet 对所有参数统一衰减，原始对 pos_embed/norm 不衰减
- **Warmup**：DSNet 无，原始有 1500 步线性 warmup

---

## 四、核心结论

### ✅ 损失函数
- **DSNet 未使用原始 Swin Transformer 的损失函数**
- 原始使用 `CrossEntropyLoss`（多分类）
- DSNet 使用 `BCEDiceLoss`（二分类专用）
- 改动原因：适配焊缝二值分割任务，Dice 损失更适合小目标

### ✅ 网络架构
- **DSNet 未使用原始 Swin Transformer 的架构**
- 原始架构：**Swin Backbone + UPerNet**（非对称）
- DSNet 架构：**SwinUNet**（对称 U-Net，解码器也用 Swin Block）
- 改动原因：
  1. U-Net 结构在医学/工业图像分割任务中更常用
  2. 对称跳跃连接更好地保留细节信息
  3. 二分类任务不需要 PSP 这样复杂的多尺度融合

### ✅ 相同之处
- **Swin Transformer Block** 的实现基本一致
- **窗口注意力机制** 完全相同
- **Patch Embedding** 和 **Patch Merging** 一致

---

## 五、设计哲学对比

### 原始 Swin Transformer
- **目标任务**：多类语义分割（ADE20K 150类，Cityscapes 19类）
- **设计理念**：通用视觉 Backbone + 可插拔解码头
- **适用场景**：大规模数据集，类别丰富，需要区分不同语义区域

### DSNet 的 SwinUNet
- **目标任务**：二值分割（焊缝检测）
- **设计理念**：端到端 U-Net 结构，专注边界和细节
- **适用场景**：工业缺陷检测，小目标分割，类别不平衡

---

## 六、推荐阅读

如果要深入理解两者的差异，建议阅读以下代码：

### DSNet 项目
1. `models/SwinTransformer/swin_unet.py` - SwinUNet 架构
2. `utils/losses.py` - BCEDiceLoss 实现
3. `train_swin.py` - 训练流程

### 原始 Swin Transformer
1. `mmseg/models/backbones/swin_transformer.py` - Backbone
2. `mmseg/models/decode_heads/uper_head.py` - UPerNet 解码器
3. `configs/_base_/models/upernet_swin.py` - 配置

---

**📝 总结**：DSNet 的 `train_swin.py` 本质上是一个**高度定制化的 Swin-UNet 变体**，损失函数和架构都针对焊缝二值分割任务重新设计，与原始 Swin Transformer 的语义分割框架有显著差异。
