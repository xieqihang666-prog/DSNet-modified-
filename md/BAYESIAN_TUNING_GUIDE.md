# 贝叶斯超参数调优指南

## 概述

本指南介绍如何使用 **Optuna** 框架进行贝叶斯超参数优化。贝叶斯优化是一种智能搜索算法，相比网格搜索和随机搜索，能用更少的试验次数找到更好的参数。

## 什么是贝叶斯优化？

### 基本原理

贝叶斯优化使用 **TPE (Tree-structured Parzen Estimator)** 算法：

1. **构建概率模型**：基于历史试验结果，建立"参数→性能"的概率模型
2. **智能采样**：选择最有可能带来改进的参数组合
3. **迭代优化**：不断更新模型，逐步逼近最优解

### 与其他方法对比

| 方法 | 搜索策略 | 试验次数 | 找到最优解概率 | 适用场景 |
|-----|---------|---------|--------------|---------|
| **网格搜索** | 遍历所有组合 | 非常多 | 100%（如果在搜索空间内） | 参数少、时间充足 |
| **随机搜索** | 随机采样 | 中等 | 中等 | 快速探索 |
| **贝叶斯优化** | 智能采样 | 较少 | 高 | ⭐ 推荐使用 |

**效率对比示例**：
- 网格搜索：测试 1000 种组合找到最优解
- 随机搜索：测试 100 种组合，找到次优解
- 贝叶斯优化：测试 50 种组合，找到最优解 ✅

---

## 快速开始

### 1. 安装依赖

```bash
# 安装 Optuna
pip install optuna

# 可视化依赖（可选）
pip install plotly kaleido
```

### 2. 运行优化

```bash
# 基础用法：运行 50 次试验
python bayesian_tuning.py

# 自定义试验次数
python bayesian_tuning.py --n_trials 100

# 调整训练配置
python bayesian_tuning.py --n_trials 50 --max_epochs 80 --early_stop 10
```

### 3. 查看结果

优化完成后，会在 `./bayesian_results/` 目录生成：

```
bayesian_results/
├── unext_stripe_YYYYMMDD_HHMMSS_best_params.json    # 最佳参数
├── unext_stripe_YYYYMMDD_HHMMSS_all_trials.json     # 所有试验记录
├── unext_stripe_YYYYMMDD_HHMMSS_report.txt          # 文本报告
├── unext_stripe_YYYYMMDD_HHMMSS_history.html        # 优化历史图
├── unext_stripe_YYYYMMDD_HHMMSS_importance.html     # 参数重要性图
├── unext_stripe_YYYYMMDD_HHMMSS_slice.html          # 参数切片图
└── unext_stripe_YYYYMMDD_HHMMSS_contour.html        # 参数等高线图
```

---

## 详细说明

### 参数搜索空间

脚本会智能搜索以下参数：

#### 1. 基础训练参数

| 参数 | 类型 | 搜索范围 | 说明 |
|-----|------|---------|------|
| `batch_size` | 类别 | [2, 4, 8, 16] | 批量大小 |
| `learning_rate` | 连续（对数） | [1e-5, 1e-2] | 学习率 ⭐ |
| `weight_decay` | 连续（对数） | [1e-6, 1e-3] | 权重衰减 |
| `img_size` | 类别 | [192, 224, 256] | 图像尺寸 |
| `min_lr` | 连续（对数） | [1e-8, 1e-5] | 最小学习率 |

#### 2. 损失函数权重（关键参数⭐）

| 参数 | 类型 | 搜索范围 | 说明 |
|-----|------|---------|------|
| `loss_dice_weight` | 连续 | [0.5, 2.0] | Dice损失权重 |
| `loss_topo_weight` | 连续 | [0.1, 1.0] | 拓扑连续性权重 ⭐⭐ |
| `loss_dir_weight` | 连续 | [0.1, 1.0] | 方向一致性权重 ⭐⭐ |
| `loss_direction` | 类别 | ['vertical', 'horizontal', 'both'] | 条纹主方向 |

#### 3. 数据增强参数

| 参数 | 类型 | 搜索范围 | 说明 |
|-----|------|---------|------|
| `aug_hflip_p` | 连续 | [0.0, 0.8] | 水平翻转概率 |
| `aug_vflip_p` | 连续 | [0.0, 0.5] | 垂直翻转概率 |
| `aug_rotate_limit` | 类别 | [10, 15, 20, 30] | 旋转角度 |
| `aug_rotate_p` | 连续 | [0.0, 0.5] | 旋转概率 |
| `aug_brightness_limit` | 连续 | [0.1, 0.3] | 亮度调整范围 |
| `aug_contrast_limit` | 连续 | [0.1, 0.3] | 对比度调整范围 |
| `aug_bc_p` | 连续 | [0.0, 0.5] | 亮度/对比度调整概率 |
| `aug_noise_var_max` | 类别 | [20, 30, 40, 50] | 噪声最大方差 |
| `aug_noise_p` | 连续 | [0.0, 0.4] | 噪声添加概率 |

---

## 核心功能详解

### 1. TPE 采样器

```python
sampler=optuna.samplers.TPESampler(
    n_startup_trials=10,  # 前10次随机探索
    seed=42
)
```

**工作原理**：
- **前10次**：随机采样，建立初始概率模型
- **之后**：根据历史结果，选择最有希望的参数

**为什么有效**？
- 避免陷入局部最优
- 平衡探索（exploration）和利用（exploitation）

---

### 2. 剪枝机制

```python
pruner=optuna.pruners.MedianPruner(
    n_startup_trials=5,
    n_warmup_steps=10
)
```

**作用**：提前停止表现不好的试验，节省时间

**示例**：
```
Trial 1: epoch 10, Dice=0.65 (中位数: 0.70) → 被剪枝 ✂️
Trial 2: epoch 10, Dice=0.75 (中位数: 0.70) → 继续训练 ✓
```

**节省时间**：约 30-40%

---

### 3. 早停机制

```python
if epochs_without_improvement >= cfg.early_stop_patience:
    print(f"早停于 epoch {epoch+1}")
    break
```

**双重保障**：
1. **Optuna剪枝**：与其他试验比较
2. **早停**：当前试验内部监控

---

### 4. 自动可视化

#### a) 优化历史图 (`_history.html`)

显示每次试验的得分变化：

```
Dice分数
  ↑
0.8│        ★ ← 最佳试验
0.7│    ●  ●●
0.6│  ●●  ●
0.5│ ●
   └─────────────→ 试验编号
```

**作用**：查看优化进展是否收敛

---

#### b) 参数重要性图 (`_importance.html`)

显示哪些参数对结果影响最大：

```
learning_rate      ████████████ 0.45
loss_topo_weight   ████████     0.32
batch_size         ████         0.15
aug_hflip_p        ██           0.08
```

**用途**：
- 重要参数（>0.3）：需要精细调整
- 次要参数（<0.1）：可以固定

---

#### c) 参数切片图 (`_slice.html`)

显示每个参数与得分的关系：

```
Dice     learning_rate
  ↑
0.8│         ●
0.7│      ●    ●
0.6│   ●         ●
   └──────────────→
   1e-5  1e-4  1e-3
```

**发现**：
- 最佳区间：1e-4 到 5e-4
- 太小/太大都不好

---

#### d) 参数等高线图 (`_contour.html`)

显示两个参数的联合影响：

```
loss_dir_weight
      ↑
  1.0 │ 🟦 🟩 🟨  ← 蓝=差, 黄=好
  0.5 │ 🟩 🟨 🟧
  0.1 │ 🟦 🟩 🟩
      └──────────→
      0.1  0.5  1.0
         loss_topo_weight
```

**用途**：发现参数之间的交互效应

---

## 使用场景

### 场景1：时间有限，快速调优

```bash
# 只运行 20 次，每次最多 50 epochs
python bayesian_tuning.py --n_trials 20 --max_epochs 50 --early_stop 10
```

**预计时间**：4-6 小时
**效果**：找到接近最优的参数

---

### 场景2：充足时间，精细优化

```bash
# 运行 100 次，每次最多 100 epochs
python bayesian_tuning.py --n_trials 100 --max_epochs 100 --early_stop 15
```

**预计时间**：20-30 小时
**效果**：找到最优参数

---

### 场景3：多阶段优化

**第一阶段**：粗调（找到大致范围）
```bash
python bayesian_tuning.py --n_trials 30 --max_epochs 50
```

**第二阶段**：精调（在第一阶段结果基础上）

修改 `BayesianConfig` 中的搜索空间，缩小范围：
```python
# 假设第一阶段发现最佳学习率在 1e-4 到 5e-4 之间
learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-4, log=True)
```

再运行：
```bash
python bayesian_tuning.py --n_trials 20 --max_epochs 80
```

---

## 结果分析

### 1. 查看最佳参数

```bash
# 方法1：查看 JSON 文件
cat bayesian_results/unext_stripe_*_best_params.json

# 方法2：查看文本报告
cat bayesian_results/unext_stripe_*_report.txt
```

输出示例：
```json
{
    "best_score": 0.8234,
    "best_params": {
        "learning_rate": 0.0003215,
        "batch_size": 8,
        "loss_topo_weight": 0.6543,
        "loss_dir_weight": 0.4321,
        ...
    }
}
```

---

### 2. 使用最佳参数训练

```bash
python train_with_best_params.py \
    --params_file bayesian_results/unext_stripe_*_best_params.json \
    --epochs 150
```

---

### 3. 理解可视化结果

#### 优化历史图分析

```
如果看到：
- 持续上升 → 优化进展良好 ✓
- 后期平稳 → 已经收敛 ✓
- 波动剧烈 → 需要更多试验或调整搜索空间 ⚠️
```

#### 参数重要性图分析

```
重要性 > 0.3 → 关键参数，需要精细调整
重要性 < 0.1 → 次要参数，可以固定为默认值
```

**示例决策**：
```
learning_rate: 0.45 → 需要更细的搜索网格
aug_hflip_p: 0.05   → 固定为 0.5，不再调整
```

---

## 高级技巧

### 1. 自定义搜索空间

编辑 `bayesian_tuning.py` 的 `objective` 函数：

```python
# 原来：
learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)

# 缩小范围（基于初步结果）：
learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-4, log=True)
```

---

### 2. 固定某些参数

```python
# 不再搜索，直接固定
batch_size = 8  # 不用 suggest
loss_dice_weight = 1.0
```

---

### 3. 增加新参数

```python
# 添加 dropout 率搜索
dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5)

# 在模型创建时使用
model = UNext_Stripe(
    num_classes=cfg.num_classes,
    drop_rate=dropout_rate  # 传入模型
)
```

---

### 4. 多目标优化

如果同时关心多个指标（如 Dice 和 IoU）：

```python
# 返回元组
return epoch_val_dice, epoch_val_iou

# 创建 study 时指定
study = optuna.create_study(
    directions=['maximize', 'maximize']  # 同时最大化两个目标
)
```

---

### 5. 断点续训

如果优化中断，可以继续：

```python
# 保存 study
import pickle
with open('study.pkl', 'wb') as f:
    pickle.dump(study, f)

# 恢复 study
with open('study.pkl', 'rb') as f:
    study = pickle.load(f)

# 继续优化
study.optimize(objective, n_trials=50)
```

---

## 常见问题

### Q1: 优化需要多长时间？

**粗略估算**：
```
单次试验时间 × 试验次数 × 完成率

示例：
- 单次试验：30分钟（100 epochs with early stop）
- 试验次数：50
- 完成率：70%（30%被剪枝）
- 总时间：30 × 50 × 0.7 = 1050 分钟 ≈ 17.5 小时
```

---

### Q2: 如何加快优化速度？

**方法**：
1. **减少 max_epochs**：从 100 降到 50
2. **减少 early_stop_patience**：从 15 降到 10
3. **启用更激进的剪枝**：调整 `n_warmup_steps`
4. **缩小搜索空间**：固定次要参数
5. **使用更小的图像尺寸**：224 → 192

---

### Q3: 如何判断优化是否充分？

**检查清单**：
- ✅ 优化历史图已经平稳（后 20% 试验没有明显提升）
- ✅ 最佳参数在搜索空间中间（不在边界）
- ✅ 至少运行了 30+ 次试验
- ✅ 参数重要性图显示关键参数已被识别

---

### Q4: 最佳参数与默认参数差异大吗？

**通常情况**：
- 学习率：差异较大（可能相差 5-10 倍）
- 损失权重：差异中等（20-50%）
- 数据增强：差异较小（10-30%）

**关键**：即使差异不大，组合效果可能显著（1-5% Dice提升）

---

### Q5: 为什么有些试验被剪枝？

**原因**：
1. **表现差**：前几个 epoch 分数明显低于历史中位数
2. **节省资源**：避免浪费时间在差参数上
3. **正常现象**：20-40% 剪枝率是合理的

**示例**：
```
Trial 10: epoch 5, Dice=0.45 (中位数: 0.60) → 剪枝
Trial 11: epoch 5, Dice=0.62 (中位数: 0.60) → 继续
```

---

## 与其他调优方法对比

### 完整对比表

| 特性 | 网格搜索 | 随机搜索 | 贝叶斯优化 |
|-----|---------|---------|-----------|
| **搜索策略** | 遍历所有组合 | 随机采样 | 智能采样 |
| **所需试验数** | 非常多 (100-1000+) | 中等 (50-100) | 较少 (30-80) |
| **找到最优概率** | 100% | 60-80% | 80-95% |
| **计算效率** | 低 | 中 | 高 ⭐ |
| **是否利用历史** | 否 | 否 | 是 ⭐ |
| **适合新手** | 是 | 是 | 是 |
| **可解释性** | 高 | 低 | 高 ⭐ |
| **可视化** | 简单 | 简单 | 丰富 ⭐ |
| **推荐指数** | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 实战建议

### 推荐工作流

```
1. 快速贝叶斯优化 (20-30 trials)
   ↓
2. 分析结果，找出重要参数
   ↓
3. 缩小搜索空间，精细优化 (20 trials)
   ↓
4. 使用最佳参数完整训练 (150 epochs)
   ↓
5. 评估测试集，必要时微调
```

### 参数调整优先级

```
高优先级（必调）:
  1. learning_rate       ⭐⭐⭐⭐⭐
  2. loss_topo_weight    ⭐⭐⭐⭐
  3. loss_dir_weight     ⭐⭐⭐⭐

中优先级（建议调）:
  4. batch_size          ⭐⭐⭐
  5. loss_dice_weight    ⭐⭐⭐
  6. img_size            ⭐⭐

低优先级（可选调）:
  7. 数据增强参数         ⭐⭐
  8. weight_decay        ⭐
```

---

## 总结

### 贝叶斯优化的优势

✅ **智能搜索**：基于历史结果优化搜索方向
✅ **高效**：用更少试验找到更好参数
✅ **自动剪枝**：节省时间和资源
✅ **丰富可视化**：深入理解参数影响
✅ **易于使用**：一键运行，自动生成报告

### 最佳实践

1. **初次使用**：20-30 trials 快速探索
2. **精细调优**：50-100 trials 深入优化
3. **分析结果**：查看可视化，理解参数影响
4. **迭代改进**：缩小搜索空间，多轮优化

### 下一步

运行优化后：
1. 查看 `_report.txt` 了解整体情况
2. 打开 `_history.html` 看优化进展
3. 查看 `_importance.html` 找关键参数
4. 使用最佳参数完整训练
5. 在测试集验证效果

---

**开始优化**：
```bash
python bayesian_tuning.py --n_trials 50
```

祝调参顺利！🚀
