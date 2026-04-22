# IterNet 集成说明

本文档说明了如何将 IterNet 模型集成到 DSNet-main 项目中，用于激光条纹分割任务。

**重要提示**: 原始 IterNet 基于 Keras/TensorFlow 实现，本集成版本已转换为 PyTorch 实现。

## 📁 新增文件

### 1. 模型文件
```
models/IterNet/
├── __init__.py          # 模块导入
└── iternet.py           # IterNet 模型实现（PyTorch 版）
```

### 2. 损失函数
```
utils/iternet_losses.py  # IterNet 多输出 BCE 损失函数
```

### 3. 训练/测试脚本
```
train_iternet_stripe.py  # IterNet 训练脚本
test_iternet_stripe.py   # IterNet 测试脚本
```

## 🔧 核心组件说明

### IterNet 模型结构

**核心思想**: 迭代式 U-Net，通过多次迭代精炼分割结果

**模型架构**:
1. **BaseUNet**: 标准 U-Net 编码器-解码器结构
   - 编码器: 4 层下采样，通道数: 32 → 64 → 128 → 256 → 512
   - 瓶颈层: 512 → 512
   - 解码器: 4 层上采样，skip connections

2. **IterationModule**: 轻量级 U-Net（共享权重）
   - 编码器: 2 层下采样
   - 瓶颈层: 128 通道
   - 解码器: 2 层上采样
   - 用于每次迭代的特征精炼

3. **迭代机制**:
   ```python
   features = BaseUNet(input)
   accumulated = [enc1_features]
   for i in range(iterations):
       output_i = Sigmoid(Conv1x1(features))
       concat = Cat(accumulated + [features])
       reduced = ReduceConv_i(concat)  # 每次迭代使用不同的降维卷积
       features = IterationModule(reduced)
       accumulated.append(features)
   final_output = Sigmoid(Conv1x1(features))
   ```

**重要修复 (2025-12-28)**:
- ✅ 修复了通道数不匹配错误
- ✅ 为每次迭代创建独立的降维卷积层
- ✅ 迭代 1: 64→32, 迭代 2: 96→32, 迭代 3: 128→32

**模型特点**:
- 多输出架构: 每次迭代产生一个输出
- 特征累积: 每次迭代使用所有之前的特征
- 共享权重: 所有迭代使用相同的 IterationModule
- 输出激活: 所有输出均已应用 sigmoid

### 损失函数

**IterNetLoss** (多输出 BCE):
```python
total_loss = Σ(BCE(iter_output_i, target)) + BCE(final_output, target)
```

**参数:**
- `iteration_weight`: 迭代输出权重 (default: 1.0)
- `final_weight`: 最终输出权重 (default: 1.0)
- `use_weighted`: 是否使用加权平均 (default: False)

**返回值:**
- `loss`: 总损失
- `loss_dict`: 包含 `{'iter1', 'iter2', 'iter3', 'final', 'total'}` 的损失字典

**可选损失函数 - IterNetBCEDiceLoss**:
结合 BCE 和 Dice Loss 的变体，可能获得更好的性能。

### 与 UNeXt-Stripe 的主要差异

| 组件 | UNeXt-Stripe | IterNet |
|------|--------------|---------|
| **架构** | 单次前向传播 | 迭代式精炼（3次迭代） |
| **输出** | 单个输出 | 多个输出（3个迭代 + 1个最终） |
| **损失函数** | BCEDiceLoss / StripeContinuityLoss | Multi-output BCE |
| **特征融合** | Skip connections | 累积特征 + 迭代精炼 |
| **参数量** | 约 1.5M | 约 12M (由于迭代模块) |

## 🚀 使用方法

### 训练

```bash
python train_iternet_stripe.py
```

**训练配置:**
- Batch size: 8
- Epochs: 100
- Iterations: 3 (迭代次数)
- Learning rate: 0.00459 (贝叶斯调优结果)
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR
- Dropout: 0.1
- 数据增强: 与 UNeXt-Stripe 完全一致

**输出:**
- 检查点保存至: `./checkpoints/iternet_stripe/`
  - `best.pth`: 最佳模型 (based on validation Dice of final output)
  - `latest.pth`: 最新模型

### 测试

```bash
python test_iternet_stripe.py
```

**测试配置:**
- Batch size: 1
- 加载检查点: `./checkpoints/iternet_stripe/best.pth`
- `save_all_iterations`: 是否保存所有迭代输出 (default: False)

**输出:**
- 预测结果保存至: `./results/iternet_stripe/`
- 标准模式: 每张图包含 原图 | GT | 预测(连续) | 预测(二值)
- 全迭代模式: 每张图包含 原图 | GT | Iter1 | Iter2 | Iter3 | Final(连续) | Final(二值)
- 统计结果: `test_stats.txt`

## 📊 训练监控

训练过程会打印以下指标:

```
[Train] Loss: X.XXXX | Dice: X.XXXX | IoU: X.XXXX
        Iter1-3: X.XXXX, X.XXXX, X.XXXX | Final: X.XXXX
[Val]   Loss: X.XXXX | Dice: X.XXXX | IoU: X.XXXX
        Iter1-3: X.XXXX, X.XXXX, X.XXXX | Final: X.XXXX
```

**注意**: Dice/IoU/F1 指标仅针对最终输出计算。

## ⚙️ 配置修改

### 修改超参数

编辑 `train_iternet_stripe.py` 中的 `Config` 类:

```python
class Config:
    # 模型配置
    num_classes = 1
    input_channels = 3
    minimum_kernel = 32      # 基础通道数
    dropout = 0.1            # Dropout 率
    iterations = 3           # 迭代次数 (1-5)

    # 训练超参数
    batch_size = 8
    num_epochs = 100
    learning_rate = 0.00459
    weight_decay = 2.61e-05

    # 损失函数权重
    loss_iteration_weight = 1.0
    loss_final_weight = 1.0
```

### 调整迭代次数

```python
iterations = 5  # 增加迭代次数可能提升精度，但会增加计算成本
```

**建议值**: 3-5 次迭代。更多迭代可能导致过拟合。

### 使用 BCE+Dice 损失

在 `train_iternet_stripe.py` 中替换损失函数:

```python
from utils.iternet_losses import IterNetBCEDiceLoss

criterion = IterNetBCEDiceLoss(
    bce_weight=0.5,
    dice_weight=0.5,
    iteration_weight=1.0,
    final_weight=1.0
).to(cfg.device)
```

## 🔍 代码组织原则

1. **数据管道**: 完全沿用 UNeXt-Stripe
   - `utils.hanfeng_dataset.HanfengDataset`
   - Albumentations 数据增强

2. **训练流程**: 与 `train_unext_stripe_continuity.py` 保持一致
   - 相同的参数组织方式
   - 相同的日志记录方式
   - 相同的 checkpoint 保存逻辑

3. **损失函数**: 使用 IterNet 原生多输出 BCE
   - 保留迭代式训练特性
   - 所有输出均参与损失计算

## 📝 关键实现细节

### 1. 多输出处理

IterNet forward 返回列表:
```python
outputs = model(images)  # [iter1_out, iter2_out, iter3_out, final_out]
loss, loss_dict = criterion(outputs, masks)
final_output = outputs[-1]  # 用于评估
```

### 2. 迭代次数的影响

- **迭代次数 = 1**: 类似标准 U-Net
- **迭代次数 = 3**: 原论文推荐值，平衡精度和速度
- **迭代次数 = 5**: 可能进一步提升精度，但训练时间增加

### 3. 特征累积机制

每次迭代会累积之前的所有特征:
```python
iteration_1: [enc1_features, base_features]
iteration_2: [enc1_features, base_features, iter1_features]
iteration_3: [enc1_features, base_features, iter1_features, iter2_features]
```

### 4. 权重初始化

使用 Kaiming 初始化 (适合 ReLU):
```python
nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
```

### 5. 从 Keras 到 PyTorch 的转换

主要差异:
- **层顺序**: Keras 中 BN 在激活后，PyTorch 中 BN 在激活前
- **Padding**: PyTorch 'same' padding 需手动计算
- **输出激活**: PyTorch 在 forward 中显式调用 sigmoid

## 🐛 已知问题和注意事项

1. **内存消耗**:
   - 迭代次数越多，内存消耗越大
   - 需要累积所有迭代的特征
   - 建议 GPU 内存 ≥ 8GB

2. **训练时间**:
   - 比标准 U-Net 慢 2-3 倍
   - 每个 batch 需要多次迭代

3. **收敛速度**:
   - 初期迭代输出可能不稳定
   - 建议训练至少 50 epochs

4. **过拟合风险**:
   - 迭代次数过多可能过拟合
   - 建议使用 dropout 和数据增强

## 📈 性能优化建议

1. **减小 batch size**: 如果 GPU 内存不足
2. **调整 minimum_kernel**: 减小基础通道数可降低内存消耗
3. **使用混合精度训练**: 可加速训练（需修改代码）
4. **梯度累积**: 模拟大 batch size

## 📚 参考

- **原始论文**: [IterNet: Retinal Image Segmentation Utilizing Structural Redundancy in Vessel Networks](https://arxiv.org/abs/1912.05763)
- **原始实现**: Keras/TensorFlow (IterNet-master)
- **本实现**: PyTorch 转换版本
- **数据集**: Hanfeng 激光条纹数据集
- **基准模型**: UNeXt-Stripe (贝叶斯调优版)

## 💡 使用提示

1. **首次训练**: 建议使用默认配置 (iterations=3)
2. **调优**: 可尝试调整迭代次数和损失权重
3. **对比**: 与 UNeXt-Stripe 和 CS²-Net 对比性能
4. **可视化**: 使用 `save_all_iterations=True` 观察迭代过程

## 📧 联系方式

如有问题，请参考原始 UNeXt-Stripe 训练流程或查看代码注释。
