"""
Rolling-UNet Loss Functions
Ported from Rolling-Unet-main project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['BCEDiceLoss']


class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross Entropy + Dice Loss

    Formula: 0.5 * BCE + Dice

    Note: This differs from DSNet's continuity loss.
    Rolling-UNet uses simpler BCE+Dice combination without
    topological or directional constraints.
    """
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice
