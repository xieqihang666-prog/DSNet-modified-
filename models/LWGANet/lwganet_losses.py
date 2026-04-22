"""
LWGANet 损失函数
适配二分类任务的 UnetFormer 损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
import numpy as np


# ============ Functional ============
def soft_dice_score(
    output: torch.Tensor, target: torch.Tensor, smooth: float = 0.0, eps: float = 1e-7, dims=None
) -> torch.Tensor:
    """计算Soft Dice Score"""
    assert output.size() == target.size()
    if dims is not None:
        intersection = torch.sum(output * target, dim=dims)
        cardinality = torch.sum(output + target, dim=dims)
    else:
        intersection = torch.sum(output * target)
        cardinality = torch.sum(output + target)
    dice_score = (2.0 * intersection + smooth) / (cardinality + smooth).clamp_min(eps)
    return dice_score


def label_smoothed_nll_loss(
    lprobs: torch.Tensor, target: torch.Tensor, epsilon: float, ignore_index=None, reduction="mean", dim=-1
) -> torch.Tensor:
    """标签平滑的NLL损失"""
    if target.dim() == lprobs.dim() - 1:
        target = target.unsqueeze(dim)

    if ignore_index is not None:
        pad_mask = target.eq(ignore_index)
        target = target.masked_fill(pad_mask, 0)
        nll_loss = -lprobs.gather(dim=dim, index=target)
        smooth_loss = -lprobs.sum(dim=dim, keepdim=True)
        nll_loss = nll_loss.masked_fill(pad_mask, 0.0)
        smooth_loss = smooth_loss.masked_fill(pad_mask, 0.0)
    else:
        nll_loss = -lprobs.gather(dim=dim, index=target)
        smooth_loss = -lprobs.sum(dim=dim, keepdim=True)
        nll_loss = nll_loss.squeeze(dim)
        smooth_loss = smooth_loss.squeeze(dim)

    if reduction == "sum":
        nll_loss = nll_loss.sum()
        smooth_loss = smooth_loss.sum()
    if reduction == "mean":
        nll_loss = nll_loss.mean()
        smooth_loss = smooth_loss.mean()

    eps_i = epsilon / lprobs.size(dim)
    loss = (1.0 - epsilon) * nll_loss + eps_i * smooth_loss
    return loss


# ============ 基础损失函数 ============
class SoftCrossEntropyLoss(nn.Module):
    """带标签平滑的交叉熵损失"""
    def __init__(self, reduction: str = "mean", smooth_factor: float = 0.0, ignore_index: int = -100, dim=1):
        super().__init__()
        self.smooth_factor = smooth_factor
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.dim = dim

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(input, dim=self.dim)
        return label_smoothed_nll_loss(
            log_prob,
            target,
            epsilon=self.smooth_factor,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            dim=self.dim,
        )


class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""
    def __init__(
        self,
        mode: str = 'multiclass',
        classes: List[int] = None,
        log_loss=False,
        from_logits=True,
        smooth: float = 0.0,
        ignore_index=None,
        eps=1e-7,
    ):
        super(DiceLoss, self).__init__()
        self.mode = mode
        self.from_logits = from_logits
        self.smooth = smooth
        self.eps = eps
        self.ignore_index = ignore_index
        self.log_loss = log_loss

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_true.size(0) == y_pred.size(0)

        if self.from_logits:
            if self.mode == 'multiclass':
                y_pred = y_pred.log_softmax(dim=1).exp()
            else:
                y_pred = F.logsigmoid(y_pred).exp()

        bs = y_true.size(0)
        num_classes = y_pred.size(1)
        dims = (0, 2)

        if self.mode == 'multiclass':
            y_true = y_true.view(bs, -1)
            y_pred = y_pred.view(bs, num_classes, -1)

            if self.ignore_index is not None:
                mask = y_true != self.ignore_index
                y_pred = y_pred * mask.unsqueeze(1)
                y_true = F.one_hot((y_true * mask).to(torch.long), num_classes)
                y_true = y_true.permute(0, 2, 1) * mask.unsqueeze(1)
            else:
                y_true = F.one_hot(y_true, num_classes)
                y_true = y_true.permute(0, 2, 1)

        scores = soft_dice_score(y_pred, y_true.type_as(y_pred), smooth=self.smooth, eps=self.eps, dims=dims)

        if self.log_loss:
            loss = -torch.log(scores.clamp_min(self.eps))
        else:
            loss = 1.0 - scores

        mask = y_true.sum(dims) > 0
        loss *= mask.to(loss.dtype)
        return loss.mean()


class WeightedLoss(nn.Module):
    """加权损失包装器"""
    def __init__(self, loss, weight=1.0):
        super().__init__()
        self.loss = loss
        self.weight = weight

    def forward(self, *input):
        return self.loss(*input) * self.weight


class JointLoss(nn.Module):
    """联合损失: 组合两个损失函数"""
    def __init__(self, first: nn.Module, second: nn.Module, first_weight=1.0, second_weight=1.0):
        super().__init__()
        self.first = WeightedLoss(first, first_weight)
        self.second = WeightedLoss(second, second_weight)

    def forward(self, *input):
        return self.first(*input) + self.second(*input)


# ============ UNetFormer 损失函数 ============
class UnetFormerLoss(nn.Module):
    """
    UNetFormer 原始损失函数 - 多分类任务
    结合 SoftCrossEntropyLoss 和 DiceLoss
    支持辅助输出
    """
    def __init__(self, ignore_index=255):
        super().__init__()
        self.main_loss = JointLoss(
            SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
            DiceLoss(smooth=0.05, ignore_index=ignore_index),
            1.0, 1.0
        )
        self.aux_loss = SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index)

    def forward(self, logits, labels):
        if self.training and isinstance(logits, (list, tuple)) and len(logits) == 2:
            logit_main, logit_aux = logits
            loss = self.main_loss(logit_main, labels) + 0.4 * self.aux_loss(logit_aux, labels)
        else:
            loss = self.main_loss(logits, labels)
        return loss


class UnetFormerBinaryLoss(nn.Module):
    """
    UNetFormer 二分类损失函数 - 适配 DSNet 二分类任务
    使用 BCE + Dice Loss
    支持辅助输出
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, aux_weight=0.4):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.aux_weight = aux_weight

        # BCE Loss
        self.bce_loss = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred, target, smooth=1e-5):
        """计算Dice Loss"""
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice

    def forward(self, logits, labels):
        """
        Args:
            logits: 模型输出
                - 训练时: (main_output, aux_output) 或 main_output
                - 推理时: main_output
            labels: Ground truth labels, shape (B, 1, H, W), 值域 [0, 1]
        """
        # 处理辅助输出
        if self.training and isinstance(logits, (list, tuple)) and len(logits) == 2:
            logit_main, logit_aux = logits

            # 主损失
            bce_main = self.bce_loss(logit_main, labels)
            dice_main = self.dice_loss(logit_main, labels)
            main_loss = self.bce_weight * bce_main + self.dice_weight * dice_main

            # 辅助损失
            bce_aux = self.bce_loss(logit_aux, labels)
            dice_aux = self.dice_loss(logit_aux, labels)
            aux_loss = self.bce_weight * bce_aux + self.dice_weight * dice_aux

            # 总损失
            total_loss = main_loss + self.aux_weight * aux_loss
        else:
            # 只有主输出
            if isinstance(logits, (list, tuple)):
                logits = logits[0]

            bce = self.bce_loss(logits, labels)
            dice = self.dice_loss(logits, labels)
            total_loss = self.bce_weight * bce + self.dice_weight * dice

        return total_loss


# 测试代码
if __name__ == '__main__':
    print("测试 UnetFormerBinaryLoss")

    # 创建测试数据
    batch_size = 2
    h, w = 224, 224

    # 模拟训练时的双输出
    logits_main = torch.randn(batch_size, 1, h, w)
    logits_aux = torch.randn(batch_size, 1, h, w)
    labels = torch.randint(0, 2, (batch_size, 1, h, w)).float()

    # 测试损失函数
    criterion = UnetFormerBinaryLoss()
    criterion.train()

    # 测试训练模式（双输出）
    loss_train = criterion((logits_main, logits_aux), labels)
    print(f"训练损失 (双输出): {loss_train.item():.4f}")

    # 测试推理模式（单输出）
    criterion.eval()
    loss_eval = criterion(logits_main, labels)
    print(f"推理损失 (单输出): {loss_eval.item():.4f}")

    print("✓ 测试通过!")
