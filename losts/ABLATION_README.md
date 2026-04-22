# 分层移位策略消融实验 - 完整指南

本指南提供了阶段4消融实验（分层移位策略）的完整自动化工作流程。

## 📋 目录

- [实验概述](#实验概述)
- [文件结构](#文件结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [详细使用说明](#详细使用说明)
- [实验配置说明](#实验配置说明)
- [结果分析](#结果分析)
- [常见问题](#常见问题)

---

## 🎯 实验概述

### 阶段4: 分层移位策略消融

本实验旨在评估不同移位策略对模型性能的影响。

| 实验编号 | 配置 | 目的 |
|---------|------|------|
| **Exp-4.1** | 完整分层移位 (Baseline) | 基准性能 |
| **Exp-4.2** | 移除所有移位操作 | 测试移位的整体作用 |
| **Exp-4.3** | 所有层使用ShallowLayerShift | 统一浅层移位 |
| **Exp-4.4** | 所有层使用MidLayerShift | 统一中层移位 |
| **Exp-4.5** | 所有层使用DeepLayerShift | 统一深层移位 |
| **Exp-4.6** | 仅Encoder使用移位 | 测试编解码器差异 |

---

## 📁 文件结构

```
DSNet-main/
├── ablation_configs/
│   └── shift_strategy_configs.py      # 实验配置文件
├── models/
│   └── UNeXt/
│       ├── UNeXt_Stripe_MultiScale.py            # 原始模型
│       └── UNeXt_Stripe_MultiScale_Configurable.py  # 可配置模型
├── run_ablation_experiments.py        # 自动化训练脚本
├── test_ablation_experiments.py       # 自动化测试脚本
├── analyze_ablation_results.py        # 结果分析脚本
├── ABLATION_README.md                 # 本文件
└── ablation_results/
    └── shift_strategy/                # 实验结果目录
        ├── exp_4_1_baseline/
        ├── exp_4_2_no_shift/
        ├── exp_4_3_uniform_shallow/
        ├── exp_4_4_uniform_mid/
        ├── exp_4_5_uniform_deep/
        ├── exp_4_6_encoder_only/
        └── analysis/                  # 分析结果
```

---

## 🔧 环境要求

```bash
# Python依赖
torch >= 1.10.0
torchvision
numpy
opencv-python
albumentations
tqdm
pandas
matplotlib
seaborn
```

---

## 🚀 快速开始

### 方法1: 运行所有实验（推荐）

```bash
# 1. 训练所有6个实验（大约需要6-10小时，取决于硬件）
python run_ablation_experiments.py --mode all

# 2. 测试所有实验
python test_ablation_experiments.py --mode all

# 3. 生成分析报告
python analyze_ablation_results.py
```

### 方法2: 运行单个实验

```bash
# 训练单个实验（例如Exp-4.2）
python run_ablation_experiments.py --mode single --exp_id exp_4_2

# 测试单个实验
python test_ablation_experiments.py --mode single --exp_id exp_4_2
```

### 方法3: 从特定实验开始

```bash
# 从Exp-4.3开始运行剩余实验
python run_ablation_experiments.py --mode all --start_from exp_4_3
```

---

## 📖 详细使用说明

### 1️⃣ 训练阶段

#### 命令参数说明

```bash
python run_ablation_experiments.py [参数]

参数:
  --mode {all, single}    运行模式
                          all: 运行所有6个实验
                          single: 运行单个实验

  --exp_id EXP_ID        单个实验ID (mode=single时使用)
                          可选值: exp_4_1, exp_4_2, ..., exp_4_6

  --start_from EXP_ID    从指定实验开始 (mode=all时使用)

  --resume               从checkpoint恢复训练
```

#### 示例

```bash
# 示例1: 运行所有实验
python run_ablation_experiments.py --mode all

# 示例2: 运行Exp-4.1（Baseline）
python run_ablation_experiments.py --mode single --exp_id exp_4_1

# 示例3: 从Exp-4.4开始运行
python run_ablation_experiments.py --mode all --start_from exp_4_4

# 示例4: 断点续训
python run_ablation_experiments.py --mode all --resume
```

#### 输出结构

每个实验会生成以下文件：

```
ablation_results/shift_strategy/exp_4_X_xxx/
├── checkpoints/
│   ├── best.pth              # 最佳模型
│   └── latest.pth            # 最新模型
├── logs/
│   └── training_history.json # 训练历史
├── config.json               # 实验配置
└── summary.json              # 实验摘要
```

---

### 2️⃣ 测试阶段

#### 命令参数说明

```bash
python test_ablation_experiments.py [参数]

参数:
  --mode {all, single}    测试模式

  --exp_id EXP_ID        单个实验ID

  --test_mode {testval, test}  测试集类型

  --no_vis               不保存可视化结果
```

#### 示例

```bash
# 示例1: 测试所有实验
python test_ablation_experiments.py --mode all

# 示例2: 测试单个实验
python test_ablation_experiments.py --mode single --exp_id exp_4_2

# 示例3: 使用test集进行测试
python test_ablation_experiments.py --mode all --test_mode test

# 示例4: 测试但不保存可视化
python test_ablation_experiments.py --mode all --no_vis
```

#### 输出结构

```
ablation_results/shift_strategy/exp_4_X_xxx/
├── test_results_testval.json  # 测试结果
├── visualizations/            # 可视化结果
│   ├── pred_sample_001.png
│   ├── true_sample_001.png
│   └── comparison_sample_001.png
```

---

### 3️⃣ 分析阶段

#### 命令参数说明

```bash
python analyze_ablation_results.py [参数]

参数:
  --ablation_dir DIR     消融实验结果目录
                         默认: ./ablation_results/shift_strategy

  --test_mode {testval, test}  使用哪个测试结果

  --output_dir DIR       输出目录
                         默认: ablation_dir/analysis
```

#### 示例

```bash
# 示例1: 分析testval结果
python analyze_ablation_results.py --test_mode testval

# 示例2: 分析test结果
python analyze_ablation_results.py --test_mode test

# 示例3: 指定输出目录
python analyze_ablation_results.py --output_dir ./my_analysis
```

#### 生成的分析文件

```
ablation_results/shift_strategy/analysis/
├── comparison_table.csv       # CSV格式对比表
├── comparison_table.tex       # LaTeX格式表格
├── metrics_comparison.png     # 指标对比柱状图
├── training_curves.png        # 训练曲线图
└── summary_report.txt         # 汇总报告
```

---

## ⚙️ 实验配置说明

### 配置文件位置

`ablation_configs/shift_strategy_configs.py`

### 配置类说明

每个实验都有独立的配置类：

```python
class Exp_4_1_Baseline(ShiftStrategyConfig):
    """完整分层移位策略"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_1_baseline"
        self.description = "完整分层移位策略 - Baseline"

        self.encoder1_shift = 'shallow'
        self.encoder2_shift = 'shallow'
        self.encoder3_shift = 'mid'
        self.patch_embed3_shift = 'mid'
        self.patch_embed4_shift = 'deep'
```

### 移位类型说明

- `'shallow'`: ShallowLayerShift - 6方向移位，shift距离=1
- `'mid'`: MidLayerShift - 7方向移位，shift距离=2-3
- `'deep'`: DeepLayerShift - 9方向移位，shift距离=4
- `'deeper'`: DeepLayerShift - 9方向移位，shift距离=6
- `None` 或 `'none'`: 不使用移位

### 自定义配置

如果需要添加新的实验配置：

```python
# 在 shift_strategy_configs.py 中添加

class Exp_4_7_Custom(ShiftStrategyConfig):
    """自定义实验"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_7_custom"
        self.description = "你的自定义配置描述"

        # 设置各层的移位类型
        self.encoder1_shift = 'mid'  # 自定义
        self.encoder2_shift = 'deep'
        # ... 其他配置
```

然后在 `AblationExperimentManager` 中注册：

```python
def __init__(self):
    self.experiments = {
        # ... 现有实验
        'exp_4_7': Exp_4_7_Custom(),  # 添加新实验
    }
```

---

## 📊 结果分析

### 查看实时训练进度

```bash
# 查看训练历史
cat ablation_results/shift_strategy/exp_4_1_baseline/logs/training_history.json

# 查看摘要
cat ablation_results/shift_strategy/exp_4_1_baseline/summary.json
```

### 对比表格示例

分析脚本会生成如下格式的对比表：

```
实验ID       描述                           Dice        IoU         F1
exp_4_1     完整分层移位策略 - Baseline     0.8845 ★    0.7923 ★    0.8756 ★
exp_4_2     移除所有移位操作                0.8623      0.7654      0.8512
exp_4_3     统一使用浅层移位策略            0.8734      0.7812      0.8689
...
```

### LaTeX表格

可直接复制到论文中：

```latex
\begin{table}[htbp]
\centering
\caption{分层移位策略消融实验结果对比}
\label{tab:ablation_shift_strategy}
\begin{tabular}{llcccc}
\hline
实验ID & 描述 & Dice & IoU & F1 & Precision \\
\hline
exp\_4\_1 & 完整分层移位策略 - Baseline & \textbf{0.8845} & \textbf{0.7923} & \textbf{0.8756} & 0.8912 \\
...
\hline
\end{tabular}
\end{table}
```

### 可视化图表

1. **指标对比柱状图**: 直观比较各实验的Dice、IoU、F1
2. **训练曲线图**: 展示所有实验的训练/验证损失和Dice曲线
3. **汇总报告**: 文本格式的关键发现和结论

---

## ❓ 常见问题

### Q1: 如何修改训练参数？

**A**: 编辑 `run_ablation_experiments.py` 中的 `AblationConfig` 类：

```python
class AblationConfig:
    num_epochs = 100        # 修改训练轮数
    batch_size = 8          # 修改batch size
    learning_rate = 0.0045  # 修改学习率
    # ...
```

### Q2: 训练中断后如何恢复？

**A**: 使用 `--resume` 参数：

```bash
python run_ablation_experiments.py --mode all --resume
```

### Q3: 如何只测试某些特定实验？

**A**: 使用单个模式逐个测试：

```bash
python test_ablation_experiments.py --mode single --exp_id exp_4_1
python test_ablation_experiments.py --mode single --exp_id exp_4_3
```

### Q4: 内存不足怎么办？

**A**: 减小batch size：

```python
# 在 run_ablation_experiments.py 中
class AblationConfig:
    batch_size = 4  # 从8改为4
```

### Q5: 如何修改数据集路径？

**A**: 修改配置类中的 `data_root`：

```python
class AblationConfig:
    data_root = r"你的数据集路径"
```

### Q6: 测试结果中Dice和训练最佳Dice不一致？

**A**: 这是正常的，因为：
- 训练最佳Dice是在验证集上
- 测试Dice是在测试集上
- 不同数据集的分布可能不同

### Q7: 如何添加更多评估指标？

**A**: 修改 `test_ablation_experiments.py` 中的 `test_model` 函数，添加自定义指标计算。

### Q8: 如何导出实验结果到Excel？

**A**: 分析脚本已经生成了CSV文件，可以直接在Excel中打开：

```
ablation_results/shift_strategy/analysis/comparison_table.csv
```

---

## 📝 实验流程总结

完整的实验流程：

```bash
# 步骤1: 运行所有训练
python run_ablation_experiments.py --mode all

# 步骤2: 测试所有模型
python test_ablation_experiments.py --mode all

# 步骤3: 生成分析报告
python analyze_ablation_results.py

# 步骤4: 查看结果
# - 打开 ablation_results/shift_strategy/analysis/comparison_table.csv
# - 查看 metrics_comparison.png
# - 查看 training_curves.png
# - 阅读 summary_report.txt
```

---

## 🎓 引用

如果使用本消融实验框架，请引用相关论文。

---

## 📧 联系方式

如有问题，请提交Issue或联系项目维护者。

---

**祝实验顺利！** 🎉
