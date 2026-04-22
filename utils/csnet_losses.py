"""
CS²-Net Loss Functions
Migrated from CS-Net-master for DSNet-main integration.
"""
import torch
from torch.autograd import Function
import torch.nn as nn


class DiceCoeff(Function):
    """Dice coefficient for individual examples"""

    @staticmethod
    def forward(ctx, input, target):
        ctx.save_for_backward(input, target)
        eps = 0.0001
        inter = torch.dot(input.view(-1), target.view(-1))
        union = torch.sum(input) + torch.sum(target) + eps

        t = (2 * inter.float() + eps) / union.float()

        # Store for backward
        ctx.inter = inter
        ctx.union = union

        return t

    @staticmethod
    def backward(ctx, grad_output):
        input, target = ctx.saved_tensors
        grad_input = grad_target = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output * 2 * (target * ctx.union - ctx.inter) / (ctx.union * ctx.union)
        if ctx.needs_input_grad[1]:
            grad_target = None

        return grad_input, grad_target


def dice_coeff(input, target):
    """Dice coefficient for batches"""
    if input.is_cuda:
        s = torch.FloatTensor(1).cuda().zero_()
    else:
        s = torch.FloatTensor(1).zero_()

    for i, c in enumerate(zip(input, target)):
        s = s + DiceCoeff.apply(c[0], c[1])

    return s / (i + 1)


def dice_coeff_loss(input, target):
    """Dice coefficient loss (1 - dice_coeff)"""
    return 1 - dice_coeff(input, target)


class CS2NetLoss(nn.Module):
    """
    CS²-Net combined loss: MSE + Dice Loss
    This is the original loss function used in CS-Net training.

    Note: Now expects logits as input (sigmoid is applied internally)
    """
    def __init__(self, mse_weight=1.0, dice_weight=1.0):
        super(CS2NetLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.mse_weight = mse_weight
        self.dice_weight = dice_weight

    def forward(self, pred_logits, target):
        """
        Args:
            pred_logits: prediction logits from model (before sigmoid), shape [B, C, H, W]
            target: ground truth mask, shape [B, C, H, W]
        Returns:
            total_loss: weighted sum of MSE and Dice loss
            loss_dict: dictionary with individual loss components
        """
        # Apply sigmoid to logits
        pred = torch.sigmoid(pred_logits)

        # MSE loss
        loss_mse = self.mse_loss(pred, target)

        # Dice loss
        loss_dice = dice_coeff_loss(pred, target)

        # Total loss
        total_loss = self.mse_weight * loss_mse + self.dice_weight * loss_dice

        # Loss dictionary for logging
        loss_dict = {
            'total': total_loss.item(),
            'mse': loss_mse.item(),
            'dice': loss_dice.item()
        }

        return total_loss, loss_dict


if __name__ == '__main__':
    # Test loss function
    pred_logits = torch.randn(2, 1, 224, 224).cuda()  # Changed to logits
    target = torch.randint(0, 2, (2, 1, 224, 224)).float().cuda()

    criterion = CS2NetLoss().cuda()
    loss, loss_dict = criterion(pred_logits, target)

    print(f"Total loss: {loss.item():.4f}")
    print(f"Loss dict: {loss_dict}")
