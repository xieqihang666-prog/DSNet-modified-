"""
IterNet Loss Functions
Multi-output BCE loss for iterative refinement
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class IterNetLoss(nn.Module):
    """
    IterNet multi-output loss function
    Uses Binary Cross-Entropy for all intermediate and final outputs

    Note: Now expects logits as input (sigmoid is applied internally via BCEWithLogitsLoss)

    Args:
        iteration_weight: weight for intermediate iteration outputs (default: 1.0)
        final_weight: weight for final output (default: 1.0)
        use_weighted: whether to use weighted sum across iterations (default: False)
    """
    def __init__(self, iteration_weight=1.0, final_weight=1.0, use_weighted=False):
        super(IterNetLoss, self).__init__()
        self.iteration_weight = iteration_weight
        self.final_weight = final_weight
        self.use_weighted = use_weighted
        # Use BCEWithLogitsLoss for numerical stability
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, outputs, target):
        """
        Args:
            outputs: list of logits [iter_out1, iter_out2, ..., final_out]
            target: ground truth mask, shape [B, C, H, W]

        Returns:
            total_loss: weighted sum of all losses
            loss_dict: dictionary with individual loss components
        """
        # outputs[-1] is final output, outputs[:-1] are iteration outputs
        iteration_outputs = outputs[:-1]
        final_output = outputs[-1]

        total_loss = 0.0
        loss_dict = {}

        # Loss for each iteration
        for i, iter_out in enumerate(iteration_outputs):
            iter_loss = self.bce_loss(iter_out, target)
            total_loss += self.iteration_weight * iter_loss
            loss_dict[f'iter{i+1}'] = iter_loss.item()

        # Loss for final output
        final_loss = self.bce_loss(final_output, target)
        total_loss += self.final_weight * final_loss
        loss_dict['final'] = final_loss.item()

        # Average loss
        if self.use_weighted:
            # Weighted average (final output has more weight)
            num_outputs = len(outputs)
            total_loss = total_loss / num_outputs
        else:
            # Simple sum
            pass

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class IterNetBCEDiceLoss(nn.Module):
    """
    IterNet loss with BCE + Dice combination
    Alternative loss function combining BCE and Dice for better performance

    Note: Now expects logits as input
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5,
                 iteration_weight=1.0, final_weight=1.0):
        super(IterNetBCEDiceLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.iteration_weight = iteration_weight
        self.final_weight = final_weight
        self.bce_loss = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred_logits, target, smooth=1.0):
        """Dice loss (applies sigmoid internally)"""
        pred = torch.sigmoid(pred_logits)
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice

    def forward(self, outputs, target):
        """
        Args:
            outputs: list of logits [iter_out1, iter_out2, ..., final_out]
            target: ground truth mask, shape [B, C, H, W]

        Returns:
            total_loss: weighted sum of all losses
            loss_dict: dictionary with individual loss components
        """
        iteration_outputs = outputs[:-1]
        final_output = outputs[-1]

        total_loss = 0.0
        loss_dict = {}

        # Loss for each iteration
        for i, iter_out in enumerate(iteration_outputs):
            bce = self.bce_loss(iter_out, target)
            dice = self.dice_loss(iter_out, target)
            iter_loss = self.bce_weight * bce + self.dice_weight * dice

            total_loss += self.iteration_weight * iter_loss
            loss_dict[f'iter{i+1}_bce'] = bce.item()
            loss_dict[f'iter{i+1}_dice'] = dice.item()

        # Loss for final output
        final_bce = self.bce_loss(final_output, target)
        final_dice = self.dice_loss(final_output, target)
        final_loss = self.bce_weight * final_bce + self.dice_weight * final_dice

        total_loss += self.final_weight * final_loss
        loss_dict['final_bce'] = final_bce.item()
        loss_dict['final_dice'] = final_dice.item()

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


if __name__ == '__main__':
    # Test loss function
    pred_outputs = [
        torch.rand(2, 1, 224, 224) for _ in range(4)  # 3 iterations + 1 final
    ]
    target = torch.randint(0, 2, (2, 1, 224, 224)).float()

    criterion = IterNetLoss()
    loss, loss_dict = criterion(pred_outputs, target)

    print(f"Total loss: {loss.item():.4f}")
    print(f"Loss dict: {loss_dict}")
