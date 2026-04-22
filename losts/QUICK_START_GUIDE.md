# 快速启动指南

本指南帮助你快速上手 DSNet-main 项目中的三个模型：UNeXt-Stripe、CS²-Net 和 IterNet。

## 🚀 快速开始

### 前置要求

```bash
# Python 依赖
pip install torch torchvision
pip install albumentations
pip install opencv-python
pip install tqdm numpy
```

### 数据准备

确保数据集位于正确路径:
```
D:/github/DSNet-main/data/hanfeng/
├── train/
│   ├── images/
│   └── masks/
└── testval/
    ├── images/
    └── masks/
```

## 📦 模型训练

### 方案一：UNeXt-Stripe（推荐入门）

**特点**: 轻量级，训练快速，条纹特化

```bash
# 训练
python train_unext_stripe_continuity.py

# 训练配置
# - 参数量: ~1.5M
# - 训练时间: ~2-3小时 (100 epochs, GTX 1080Ti)
# - 损失函数: StripeContinuityLoss
```

**检查点位置**: `./checkpoints/unext_stripe_continuity/best.pth`

---

### 方案二：CS²-Net（平衡性能）

**特点**: 双重注意力，精度和速度平衡

```bash
# 训练
python train_cs2net_stripe.py

# 训练配置
# - 参数量: ~8M
# - 训练时间: ~6-8小时 (100 epochs, GTX 1080Ti)
# - 损失函数: MSE + Dice Loss
```

**检查点位置**: `./checkpoints/cs2net_stripe/best.pth`

**集成文档**: 查看 `CS2NET_INTEGRATION.md`

---

### 方案三：IterNet（追求精度）

**特点**: 迭代式精炼，最高精度

```bash
# 训练
python train_iternet_stripe.py

# 训练配置
# - 参数量: ~12M
# - 训练时间: ~8-10小时 (100 epochs, GTX 1080Ti)
# - 损失函数: Multi-output BCE
# - 迭代次数: 3
```

**检查点位置**: `./checkpoints/iternet_stripe/best.pth`

**集成文档**: 查看 `ITERNET_INTEGRATION.md`

---

## 🧪 模型测试

### UNeXt-Stripe

```bash
python test_unext_stripe_continuity.py
```

**结果位置**: `./results/unext_stripe_continuity/`

### CS²-Net

```bash
python test_cs2net_stripe.py
```

**结果位置**: `./results/cs2net_stripe/`

### IterNet

```bash
# 标准测试（仅最终输出）
python test_iternet_stripe.py

# 查看所有迭代过程（修改配置）
# 在 test_iternet_stripe.py 中设置:
# save_all_iterations = True
```

**结果位置**: `./results/iternet_stripe/`

## 📊 结果可视化

所有测试脚本都会生成可视化结果：

```
results/[model_name]/
├── test_0001.png    # 可视化: 原图 | GT | 预测
├── test_0002.png
├── ...
└── test_stats.txt   # 统计结果
```

**可视化格式**:
- **UNeXt/CS²-Net**: `原图 | GT | 预测(连续) | 预测(二值)`
- **IterNet (标准)**: `原图 | GT | 预测(连续) | 预测(二值)`
- **IterNet (全迭代)**: `原图 | GT | Iter1 | Iter2 | Iter3 | Final | Final(二值)`

## 🔧 常见配置修改

### 调整 batch size

所有训练脚本中，找到 `Config` 类:

```python
class Config:
    batch_size = 4  # 减小 batch size（如果 GPU 内存不足）
```

### 调整训练轮数

```python
class Config:
    num_epochs = 50  # 快速实验可减少轮数
```

### 修改数据路径

```python
class Config:
    data_root = r"your/custom/data/path"
```

### IterNet 特有: 调整迭代次数

```python
class Config:
    iterations = 5  # 增加迭代次数（可能提升精度但更慢）
```

## 📈 训练监控

### 终端输出

训练过程中会显示实时指标:

```
Epoch 10/100 [Train]: 100%|████████| 125/125
[Train] Loss: 0.1234 | Dice: 0.8567 | IoU: 0.7890
[Val]   Loss: 0.1567 | Dice: 0.8234 | IoU: 0.7456
★ 保存最佳模型, Dice: 0.8234
```

### 检查点文件

每个模型会保存两个检查点:
- `best.pth`: 验证集 Dice 最高的模型
- `latest.pth`: 最新的模型

## 🎯 选择建议

### 场景一：快速验证想法
**推荐**: UNeXt-Stripe
- ✅ 训练快 (~2小时)
- ✅ 内存占用小
- ✅ 推理速度快

### 场景二：论文对比实验
**推荐**: 三个模型都训练
- 📊 完整的对比数据
- 📈 不同架构的性能差异
- 📝 参考 `MODEL_COMPARISON.md`

### 场景三：实际应用部署
**推荐**: UNeXt-Stripe 或 CS²-Net
- 🚀 UNeXt: 移动端 / 边缘设备
- ⚖️ CS²-Net: 服务器 / 高性能设备

### 场景四：追求最高精度
**推荐**: IterNet
- 🏆 多次迭代精炼
- 🎨 边缘细节最好
- ⏱️ 可接受较长训练时间

## 🐛 常见问题

### Q1: CUDA out of memory

**解决方案**:
1. 减小 batch_size: `batch_size = 4` 或 `2`
2. 减小图像尺寸: `img_size = 192`
3. 使用 gradient accumulation（需修改代码）

### Q2: 训练 loss 不下降

**解决方案**:
1. 检查数据路径是否正确
2. 检查 mask 格式 (应为 0-1 或 0-255)
3. 降低学习率: `learning_rate = 1e-4`

### Q3: IterNet 训练很慢

**正常现象**: IterNet 每个 batch 需要多次迭代
- 预期速度: 约为 UNeXt 的 1/3
- 可减少 `iterations` 加速

### Q4: 测试结果在哪里

**位置**:
```
./results/[model_name]/
├── *.png           # 可视化结果
└── test_stats.txt  # 统计指标
```

## 📚 进阶使用

### 模型集成

查看详细文档:
- CS²-Net: `CS2NET_INTEGRATION.md`
- IterNet: `ITERNET_INTEGRATION.md`
- 对比分析: `MODEL_COMPARISON.md`

### 自定义损失函数

参考现有损失函数实现:
- `utils/continuity_losses.py` (UNeXt)
- `utils/csnet_losses.py` (CS²-Net)
- `utils/iternet_losses.py` (IterNet)

### 超参数调优

当前配置已基于贝叶斯优化，但仍可调整:
- 学习率相关: `learning_rate`, `min_lr`, `weight_decay`
- 数据增强: `get_transforms()` 中的概率参数
- 损失权重: 各模型配置文件中的权重参数

## 🎓 学习路径

### 第一天：环境搭建 + UNeXt 训练
1. ✅ 安装依赖
2. ✅ 准备数据
3. ✅ 训练 UNeXt-Stripe
4. ✅ 查看结果

### 第二天：CS²-Net 训练
1. ✅ 阅读 `CS2NET_INTEGRATION.md`
2. ✅ 训练 CS²-Net
3. ✅ 对比 UNeXt 和 CS²-Net 结果

### 第三天：IterNet 训练
1. ✅ 阅读 `ITERNET_INTEGRATION.md`
2. ✅ 训练 IterNet
3. ✅ 可视化迭代过程

### 第四天：对比分析
1. ✅ 阅读 `MODEL_COMPARISON.md`
2. ✅ 汇总三个模型的指标
3. ✅ 撰写实验报告

## 📞 获取帮助

遇到问题时:
1. 📖 查看对应模型的集成文档
2. 🔍 检查错误信息和堆栈跟踪
3. 🐛 检查数据格式和路径
4. 💡 参考代码注释

## ✅ 快速检查清单

开始训练前确认:
- [ ] GPU 可用 (`torch.cuda.is_available()`)
- [ ] 数据路径正确
- [ ] 磁盘空间充足 (≥10GB)
- [ ] GPU 内存充足 (≥6GB 推荐)

## 🎉 开始实验

选择一个模型，运行训练命令，开始你的实验之旅！

```bash
# 推荐从这个开始
python train_unext_stripe_continuity.py
```

---

*祝实验顺利！*

*最后更新: 2025-12-28*
