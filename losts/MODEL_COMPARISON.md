# 模型对比总结

本文档对比了集成到 DSNet-main 的三个模型：UNeXt-Stripe、CS²-Net 和 IterNet。

## 📊 模型架构对比

| 模型 | 架构特点 | 参数量 | 创新点 |
|------|---------|--------|--------|
| **UNeXt-Stripe** | ConvNeXt + TokenMixer | ~1.5M | 条纹特化设计，轻量级 |
| **CS²-Net** | ResNet + Affinity Attention | ~8M | 空间+通道双重注意力 |
| **IterNet** | 迭代式 U-Net | ~12M | 多次迭代精炼 |

## 🔧 核心组件对比

### 编码器

| 模型 | 编码器类型 | 通道数 | 下采样层数 |
|------|-----------|--------|-----------|
| UNeXt-Stripe | ConvNeXt Block | 32→64→128→160→256 | 4 |
| CS²-Net | ResEncoder (残差) | 32→64→128→256→512 | 4 |
| IterNet | 标准 Conv Block | 32→64→128→256→512 | 4 |

### 注意力机制

| 模型 | 注意力类型 | 位置 |
|------|-----------|------|
| UNeXt-Stripe | TokenMixer (Shift + MLP) | 每个下采样阶段 |
| CS²-Net | Affinity Attention (空间+通道) | 瓶颈层 |
| IterNet | 无显式注意力 | - |

### 解码器

| 模型 | 解码器类型 | 特殊设计 |
|------|-----------|---------|
| UNeXt-Stripe | 标准上采样 + Skip | Shift 操作 |
| CS²-Net | 标准上采样 + Skip | - |
| IterNet | 迭代式精炼 | 特征累积 |

## 🎯 输出与损失函数

### 模型输出

| 模型 | 输出数量 | 输出类型 | 激活函数 |
|------|---------|---------|---------|
| UNeXt-Stripe | 1 | Logits | 无（需后处理） |
| CS²-Net | 1 | 概率值 | Sigmoid（内置） |
| IterNet | 4 (3 iter + 1 final) | 概率值 | Sigmoid（内置） |

### 损失函数

| 模型 | 损失类型 | 损失组件 | 权重配置 |
|------|---------|---------|---------|
| UNeXt-Stripe | BCEDiceLoss / StripeContinuityLoss | BCE + Dice (+ Topo + Dir) | 可调 |
| CS²-Net | MSE + Dice | MSE + Dice | 1.0 + 1.0 |
| IterNet | Multi-output BCE | BCE × 4 | iter:1.0, final:1.0 |

## 🚀 训练配置对比

### 超参数（均沿用 UNeXt 贝叶斯调优结果）

| 参数 | UNeXt-Stripe | CS²-Net | IterNet |
|------|-------------|---------|---------|
| Batch Size | 8 | 8 | 8 |
| Learning Rate | 0.00459 | 0.00459 | 0.00459 |
| Weight Decay | 2.61e-05 | 2.61e-05 | 2.61e-05 |
| Epochs | 100 | 100 | 100 |
| Optimizer | AdamW | AdamW | AdamW |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR | CosineAnnealingLR |
| Image Size | 224 | 224 | 224 |

### 特殊参数

| 模型 | 特殊参数 | 默认值 | 说明 |
|------|---------|--------|------|
| UNeXt-Stripe | topo_weight, dir_weight | 0.78, 0.61 | 连续性损失权重 |
| CS²-Net | mse_weight, dice_weight | 1.0, 1.0 | MSE+Dice 权重 |
| IterNet | iterations, dropout | 3, 0.1 | 迭代次数和 dropout |

## 💾 文件结构对比

### UNeXt-Stripe
```
models/UNeXt/
├── UNeXt_Stripe_MultiScale.py
utils/
├── continuity_losses.py
train_unext_stripe_continuity.py
```

### CS²-Net
```
models/CSNet/
├── csnet.py
├── __init__.py
utils/
├── csnet_losses.py
train_cs2net_stripe.py
test_cs2net_stripe.py
CS2NET_INTEGRATION.md
```

### IterNet
```
models/IterNet/
├── iternet.py
├── __init__.py
utils/
├── iternet_losses.py
train_iternet_stripe.py
test_iternet_stripe.py
ITERNET_INTEGRATION.md
```

## 📈 性能预期

### 计算复杂度

| 模型 | FLOPs (相对) | 内存占用 | 推理速度 |
|------|-------------|---------|---------|
| UNeXt-Stripe | 1.0× (基准) | 低 | 最快 |
| CS²-Net | ~3.5× | 中 | 中等 |
| IterNet | ~4.5× (3 iterations) | 高 | 较慢 |

### 精度预期

| 模型 | Dice 预期 | 优势场景 | 劣势场景 |
|------|-----------|---------|---------|
| UNeXt-Stripe | 基准 | 条纹连续性 | 复杂背景 |
| CS²-Net | +2-3% | 空间细节 | 计算资源有限 |
| IterNet | +3-5% | 边缘精细化 | 训练时间长 |

## 🎯 应用场景建议

### UNeXt-Stripe
**适用于:**
- ✅ 实时性要求高
- ✅ 计算资源有限
- ✅ 条纹形状规则

**不适用于:**
- ❌ 复杂背景干扰
- ❌ 多尺度目标

### CS²-Net
**适用于:**
- ✅ 需要空间注意力
- ✅ 细节要求高
- ✅ 中等计算资源

**不适用于:**
- ❌ 实时应用
- ❌ 移动端部署

### IterNet
**适用于:**
- ✅ 精度优先
- ✅ 边缘细节关键
- ✅ 充足训练时间

**不适用于:**
- ❌ 实时推理
- ❌ 内存受限环境
- ❌ 快速原型验证

## 🔬 实验建议

### 基线对比实验
```bash
# 1. 训练 UNeXt-Stripe (基线)
python train_unext_stripe_continuity.py

# 2. 训练 CS²-Net
python train_cs2net_stripe.py

# 3. 训练 IterNet
python train_iternet_stripe.py
```

### 测试对比
```bash
# 测试所有模型
python test_unext_stripe_continuity.py
python test_cs2net_stripe.py
python test_iternet_stripe.py

# 对比结果
# - 检查 results/ 目录下的可视化结果
# - 对比 test_stats.txt 中的数值指标
```

## 📊 推荐选择矩阵

| 需求维度 | 推荐模型 | 原因 |
|---------|---------|------|
| **最高精度** | IterNet | 多次迭代精炼 |
| **最快速度** | UNeXt-Stripe | 参数量最小 |
| **平衡性能** | CS²-Net | 精度和速度兼顾 |
| **边缘质量** | IterNet | 迭代式边界优化 |
| **条纹连续性** | UNeXt-Stripe | 特化的连续性损失 |
| **空间细节** | CS²-Net | Affinity Attention |
| **移动部署** | UNeXt-Stripe | 轻量级设计 |
| **GPU 训练** | CS²-Net 或 IterNet | 充分利用 GPU |

## 🔄 混合策略

### 知识蒸馏
- 教师模型: IterNet (最高精度)
- 学生模型: UNeXt-Stripe (最快速度)

### 集成学习
- 三个模型的预测结果融合
- 投票或加权平均

### 两阶段方法
1. 第一阶段: UNeXt-Stripe 快速定位
2. 第二阶段: IterNet 精细化边界

## 📝 总结

| 模型 | 一句话总结 |
|------|-----------|
| UNeXt-Stripe | 轻量快速，条纹特化 |
| CS²-Net | 双重注意力，平衡性能 |
| IterNet | 迭代精炼，追求极致 |

**推荐起点**: 从 UNeXt-Stripe 开始，如需提升精度再尝试 CS²-Net 或 IterNet。

---

*最后更新: 2025-12-28*
