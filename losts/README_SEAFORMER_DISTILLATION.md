# SeaFormer 多分辨率蒸馏训练

这个项目实现了 SeaFormer 的多分辨率蒸馏训练方法，参考 SeaFormer++ 论文中的知识蒸馏策略。

## 文件说明

### 1. 损失函数
**文件**: `utils/seaformer_distillation_losses.py`

实现了多分辨率蒸馏损失，包含四个损失项：

- **L_cls**: 学生网络输出与真实标签的交叉熵
- **L_cross**: 学生上采样特征输入教师分割头的输出损失
- **L_feat**: 负余弦相似度（学生vs教师特征对齐）
- **L_out**: 输出logits的KL散度

总损失：
```
L = L_cls + L_cross + L_feat + L_out
```

### 2. 模型包装器
**文件**: `models/Seaformer/Seaformer_Distillation.py`

提供了支持特征提取的 SeaFormer 包装器，用于蒸馏训练。

主要功能：
- 返回最终输出和中间特征
- 支持多种模型尺寸（tiny, small, base, large）

### 3. 训练脚本
**文件**: `train_seaformer_distillation.py`

完整的蒸馏训练脚本，参数配置参照 `train_unext_stripe_continuity.py`。

## 使用方法

### 基本训练（不使用蒸馏）

```python
python train_seaformer_distillation.py
```

默认配置：
- 学生模型：SeaFormer-Tiny
- 批次大小：8
- 学习率：0.00459（贝叶斯优化结果）
- 图像尺寸：224x224
- 训练轮数：100

### 使用蒸馏训练

1. **准备教师模型**

   首先训练一个较大的教师模型（如 SeaFormer-Base）：
   ```python
   # 在 Config 类中修改：
   use_distillation = False
   # 训练完成后保存为 teacher.pth
   ```

2. **配置蒸馏训练**

   在 `train_seaformer_distillation.py` 的 `Config` 类中修改：
   ```python
   # 启用蒸馏
   use_distillation = True
   use_teacher = True

   # 设置教师模型路径
   teacher_checkpoint = "./checkpoints/seaformer_teacher/best.pth"

   # 损失权重
   loss_cls_weight = 1.0
   loss_cross_weight = 1.0
   loss_feat_weight = 1.0
   loss_out_weight = 1.0
   temperature = 4.0
   ```

3. **运行蒸馏训练**
   ```python
   python train_seaformer_distillation.py
   ```

## 配置参数说明

### 数据集配置
```python
data_root = r"D:\github\DSNet-main\data\hanfeng"
train_mode = "train"
val_mode = "testval"
```

### 训练参数（参照 train_unext_stripe_continuity.py）
```python
num_classes = 1                        # 类别数
batch_size = 8                         # 批次大小
num_epochs = 100                       # 训练轮数
learning_rate = 0.0045881565491609705  # 学习率（贝叶斯优化）
weight_decay = 2.6100256506134754e-05  # 权重衰减
img_size = 224                         # 图像尺寸
min_lr = 2.2844556850020493e-08        # 最小学习率
```

### 蒸馏参数
```python
use_distillation = True      # 是否使用蒸馏
use_teacher = True           # 是否使用教师模型
teacher_checkpoint = None    # 教师模型权重路径
freeze_teacher = True        # 是否冻结教师模型

# 损失权重
loss_cls_weight = 1.0        # L_cls权重
loss_cross_weight = 1.0      # L_cross权重
loss_feat_weight = 1.0       # L_feat权重
loss_out_weight = 1.0        # L_out权重
temperature = 4.0            # KL散度温度参数
```

### 数据增强（贝叶斯优化结果）
```python
HorizontalFlip(p=0.342)
VerticalFlip(p=0.013)
Rotate(limit=20, p=0.254)
RandomBrightnessContrast(
    brightness_limit=0.282,
    contrast_limit=0.150,
    p=0.205
)
GaussNoise(var_limit=(10, 20), p=0.064)
```

## 模型架构选择

在 `train_seaformer_distillation.py` 中可以选择不同的模型尺寸：

```python
# 学生模型（小模型）
model = SeaFormerDistillationWrapper(
    num_classes=cfg.num_classes,
    model_type='tiny',  # 选项: 'tiny', 'small', 'base', 'large'
    pretrained=False
)

# 教师模型（大模型）
teacher_model = SeaFormerDistillationWrapper(
    num_classes=cfg.num_classes,
    model_type='base',  # 通常使用更大的模型作为教师
    pretrained=False
)
```

## 训练输出

训练过程会显示详细的损失信息：

```
Epoch 1/100 [Train]: 100%|██████████| loss: 0.4532, Dice: 0.7123, cls: 0.234, out: 0.112

[Train] Loss: 0.4532 | Dice: 0.7123 | IoU: 0.6543
        L_cls: 0.2340 | L_cross: 0.0123 | L_feat: 0.0945 | L_out: 0.1124
[Val]   Loss: 0.4123 | Dice: 0.7456 | IoU: 0.6789
        L_cls: 0.2134 | L_cross: 0.0098 | L_feat: 0.0812 | L_out: 0.1079
★ 保存最佳模型, Dice: 0.7456
```

## 注意事项

1. **教师模型选择**：建议使用比学生模型更大的模型作为教师（如学生用 tiny，教师用 base）

2. **温度参数**：KL散度的温度参数默认为4.0，可以根据具体任务调整（1-10之间）

3. **损失权重**：四个损失项的权重默认都为1.0，可以根据验证集表现进行调整

4. **显存占用**：蒸馏训练需要同时加载教师和学生模型，显存占用会增加

5. **训练时间**：由于需要计算教师模型的前向传播，训练时间会增加约30-50%

## 参考

- SeaFormer: Squeeze-enhanced Axial Transformer for Mobile Semantic Segmentation (ICLR 2023)
- SeaFormer++: Squeeze-enhanced Axial Transformer for Mobile Visual Recognition (IJCV 2025)
- 训练参数配置参考: `train_unext_stripe_continuity.py`
