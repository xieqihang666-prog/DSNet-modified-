"""
SeaFormer 多分辨率蒸馏损失函数
Multi-Resolution Distillation Loss for SeaFormer

包含四个损失项：
L = L_cls + L_cross + L_feat + L_out
- L_cls: 学生网络输出与真实标签的交叉熵
- L_cross: 学生上采样特征输入教师分割头的输出损失
- L_feat: 负余弦相似度（学生vs教师特征对齐）
- L_out: 输出logits的KL散度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionDistillationLoss(nn.Module):
    """
    多分辨率蒸馏损失

    Args:
        num_classes: 类别数
        cls_weight: L_cls权重（默认1.0）
        cross_weight: L_cross权重（默认1.0）
        feat_weight: L_feat权重（默认1.0）
        out_weight: L_out权重（默认1.0）
        temperature: KL散度的温度参数（默认4.0）
        ignore_index: 忽略的类别索引（默认255）
    """

    def __init__(
        self,
        num_classes=1,
        cls_weight=1.0,
        cross_weight=1.0,
        feat_weight=1.0,
        out_weight=1.0,
        temperature=4.0,
        ignore_index=255
    ):
        super(MultiResolutionDistillationLoss, self).__init__()

        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.cross_weight = cross_weight
        self.feat_weight = feat_weight
        self.out_weight = out_weight
        self.temperature = temperature
        self.ignore_index = ignore_index

        # 交叉熵损失（用于L_cls和L_cross）
        if num_classes == 1:
            # 二分类使用BCE
            self.ce_loss = nn.BCEWithLogitsLoss()
        else:
            # 多分类使用交叉熵
            self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, student_output, teacher_output, student_feats, teacher_feats, targets):
        """
        前向传播计算损失

        Args:
            student_output: 学生网络的输出logits [B, C, H, W]
            teacher_output: 教师网络的输出logits [B, C, H, W]
            student_feats: 学生网络的中间特征 [B, C_feat, H_feat, W_feat]
            teacher_feats: 教师网络的中间特征 [B, C_feat, H_feat, W_feat]
            targets: 真实标签 [B, 1, H, W] 或 [B, H, W]

        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """

        loss_dict = {}

        # ===== L_cls: 学生输出与真实标签的交叉熵 =====
        if self.num_classes == 1:
            # 二分类
            loss_cls = self.ce_loss(student_output, targets.float())
        else:
            # 多分类
            if targets.dim() == 4:
                targets = targets.squeeze(1)
            loss_cls = self.ce_loss(student_output, targets.long())

        loss_dict['cls'] = loss_cls.item()

        # ===== L_cross: 学生特征上采样后输入教师分割头的损失 =====
        # 这里假设student_feats已经过教师的decode head处理
        # 如果需要，可以在外部处理后传入
        if teacher_output is not None:
            # 将student_feats上采样到与teacher_output相同的尺寸
            student_feats_up = F.interpolate(
                student_feats,
                size=teacher_output.shape[2:],
                mode='bilinear',
                align_corners=False
            )

            # 计算上采样后的特征与教师输出的交叉熵
            if self.num_classes == 1:
                loss_cross = self.ce_loss(student_feats_up, torch.sigmoid(teacher_output))
            else:
                loss_cross = F.cross_entropy(
                    student_feats_up,
                    teacher_output.argmax(dim=1),
                    ignore_index=self.ignore_index
                )
        else:
            loss_cross = torch.tensor(0.0, device=student_output.device)

        loss_dict['cross'] = loss_cross.item() if isinstance(loss_cross, torch.Tensor) else loss_cross

        # ===== L_feat: 负余弦相似度（特征对齐）=====
        if teacher_feats is not None:
            # 确保student_feats和teacher_feats尺寸一致
            if student_feats.shape != teacher_feats.shape:
                student_feats = F.interpolate(
                    student_feats,
                    size=teacher_feats.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            # 计算余弦相似度
            # 展平特征图: [B, C, H, W] -> [B, C, H*W]
            student_feats_flat = student_feats.flatten(2)
            teacher_feats_flat = teacher_feats.flatten(2)

            # 归一化
            student_feats_norm = F.normalize(student_feats_flat, p=2, dim=1)
            teacher_feats_norm = F.normalize(teacher_feats_flat, p=2, dim=1)

            # 计算余弦相似度 (逐位置计算)
            cosine_sim = (student_feats_norm * teacher_feats_norm).sum(dim=1).mean()

            # 负余弦相似度作为损失
            loss_feat = 1.0 - cosine_sim
        else:
            loss_feat = torch.tensor(0.0, device=student_output.device)

        loss_dict['feat'] = loss_feat.item() if isinstance(loss_feat, torch.Tensor) else loss_feat

        # ===== L_out: 输出logits的KL散度 =====
        if teacher_output is not None:
            # 确保尺寸一致
            if student_output.shape != teacher_output.shape:
                student_output_resized = F.interpolate(
                    student_output,
                    size=teacher_output.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            else:
                student_output_resized = student_output

            # 使用温度缩放的KL散度
            if self.num_classes == 1:
                # 二分类：使用sigmoid
                student_probs = torch.sigmoid(student_output_resized / self.temperature)
                teacher_probs = torch.sigmoid(teacher_output / self.temperature)

                # KL散度 for binary classification
                loss_out = F.binary_cross_entropy(
                    student_probs,
                    teacher_probs,
                    reduction='mean'
                ) * (self.temperature ** 2)
            else:
                # 多分类：使用softmax
                student_log_probs = F.log_softmax(student_output_resized / self.temperature, dim=1)
                teacher_probs = F.softmax(teacher_output / self.temperature, dim=1)

                # KL散度
                loss_out = F.kl_div(
                    student_log_probs,
                    teacher_probs,
                    reduction='batchmean'
                ) * (self.temperature ** 2)
        else:
            loss_out = torch.tensor(0.0, device=student_output.device)

        loss_dict['out'] = loss_out.item() if isinstance(loss_out, torch.Tensor) else loss_out

        # ===== 总损失 =====
        total_loss = (
            self.cls_weight * loss_cls +
            self.cross_weight * loss_cross +
            self.feat_weight * loss_feat +
            self.out_weight * loss_out
        )

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class SimplifiedDistillationLoss(nn.Module):
    """
    简化版蒸馏损失（当没有教师模型时使用）
    只使用L_cls损失
    """

    def __init__(self, num_classes=1, ignore_index=255):
        super(SimplifiedDistillationLoss, self).__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index

        if num_classes == 1:
            self.ce_loss = nn.BCEWithLogitsLoss()
        else:
            self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, outputs, targets):
        """
        Args:
            outputs: 模型输出 [B, C, H, W]
            targets: 真实标签 [B, 1, H, W] 或 [B, H, W]

        Returns:
            loss: 损失值
            loss_dict: 损失字典
        """

        if self.num_classes == 1:
            loss = self.ce_loss(outputs, targets.float())
        else:
            if targets.dim() == 4:
                targets = targets.squeeze(1)
            loss = self.ce_loss(outputs, targets.long())

        loss_dict = {
            'total': loss.item(),
            'cls': loss.item(),
            'cross': 0.0,
            'feat': 0.0,
            'out': 0.0
        }

        return loss, loss_dict
