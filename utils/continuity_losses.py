"""
连续性损失函数
用于增强激光条纹预测的连续性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologyLoss(nn.Module):
    """
    拓扑损失 - 基于边缘/骨架的连续性约束

    原理:
    - 使用Sobel算子提取边缘特征
    - 预测的边缘应该与GT边缘一致
    - 连续的条纹有连续的边缘

    优势:
    - 简单有效
    - 可微分，易于训练
    - 对断裂敏感
    """
    def __init__(self):
        super().__init__()

        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W) 预测概率图 [0-1]
            target: (B, 1, H, W) GT掩码 [0-1]

        Returns:
            loss: 标量
        """
        # 确保 Sobel 卷积核在正确的设备上
        sobel_x = self.sobel_x.to(pred.device)
        sobel_y = self.sobel_y.to(pred.device)

        # 提取pred的边缘
        pred_edge_x = F.conv2d(pred, sobel_x, padding=1)
        pred_edge_y = F.conv2d(pred, sobel_y, padding=1)
        pred_edge = torch.sqrt(pred_edge_x**2 + pred_edge_y**2 + 1e-6)

        # 提取target的边缘
        target_edge_x = F.conv2d(target, sobel_x, padding=1)
        target_edge_y = F.conv2d(target, sobel_y, padding=1)
        target_edge = torch.sqrt(target_edge_x**2 + target_edge_y**2 + 1e-6)

        # 边缘一致性损失
        edge_loss = F.mse_loss(pred_edge, target_edge)

        return edge_loss


class DirectionalConsistencyLoss(nn.Module):
    """
    方向一致性损失

    原理:
    - 连续的条纹，预测值应该平滑变化
    - 断裂的地方，预测值会剧烈变化（梯度大）
    - 惩罚预测值的二阶导数（梯度变化）

    适用:
    - 条纹类目标
    - 要求连续性
    """
    def __init__(self, direction='vertical'):
        super().__init__()
        self.direction = direction

    def forward(self, pred):
        """
        Args:
            pred: (B, 1, H, W) 预测概率图

        Returns:
            loss: 标量
        """
        if self.direction == 'vertical' or self.direction == 'both':
            # 垂直方向一阶梯度
            grad_v = pred[:, :, 1:, :] - pred[:, :, :-1, :]

            # 垂直方向二阶梯度（梯度变化）
            grad_vv = grad_v[:, :, 1:, :] - grad_v[:, :, :-1, :]

            # 惩罚梯度剧烈变化
            loss_v = grad_vv.abs().mean()

        if self.direction == 'horizontal' or self.direction == 'both':
            # 水平方向一阶梯度
            grad_h = pred[:, :, :, 1:] - pred[:, :, :, :-1]

            # 水平方向二阶梯度
            grad_hh = grad_h[:, :, :, 1:] - grad_h[:, :, :, :-1]

            loss_h = grad_hh.abs().mean()

        if self.direction == 'vertical':
            return loss_v
        elif self.direction == 'horizontal':
            return loss_h
        else:  # both
            return (loss_v + loss_h) / 2


class ConnectivityLoss(nn.Module):
    """
    连通性损失 - 基于连通域分析

    原理:
    - 使用池化近似连通域检测
    - 惩罚过多的孤立区域

    注意:
    - 这是近似方法，不是精确的连通域分析
    - 更精确的方法需要CPU操作（cv2.connectedComponents）
    """
    def __init__(self, pool_size=5):
        super().__init__()
        self.pool_size = pool_size

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W) 预测概率图 [0-1]
            target: (B, 1, H, W) GT掩码

        Returns:
            loss: 标量
        """
        # 二值化
        pred_binary = (pred > 0.5).float()

        # 使用MaxPool检测孤立区域
        # 如果一个像素在pool_size×pool_size范围内是孤立的，
        # 则MaxPool后该像素附近值会很小
        pooled = F.max_pool2d(
            pred_binary,
            kernel_size=self.pool_size,
            stride=1,
            padding=self.pool_size // 2
        )

        # 孤立像素：pred_binary=1但pooled值小
        isolated = pred_binary * (1 - pooled)

        # 惩罚孤立像素
        loss = isolated.sum() / (pred_binary.sum() + 1e-6)

        return loss


class StripeContinuityLoss(nn.Module):
    """
    条纹连续性组合损失

    组合多个损失函数以增强连续性:
    1. BCE/Dice: 基础像素级损失
    2. TopologyLoss: 边缘/骨架连续性
    3. DirectionalConsistencyLoss: 方向一致性
    4. (可选) ConnectivityLoss: 连通性

    使用建议:
    - 先用默认权重
    - 如果连续性不够，增大topo_weight和dir_weight
    - 如果出现过度平滑，减小dir_weight
    """
    def __init__(self,
                 use_bce=True,
                 use_dice=True,
                 use_topo=True,
                 use_dir=True,
                 use_conn=False,
                 bce_weight=1.0,
                 dice_weight=1.0,
                 topo_weight=0.5,
                 dir_weight=0.3,
                 conn_weight=0.2,
                 direction='vertical'):
        super().__init__()

        self.use_bce = use_bce
        self.use_dice = use_dice
        self.use_topo = use_topo
        self.use_dir = use_dir
        self.use_conn = use_conn

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.topo_weight = topo_weight
        self.dir_weight = dir_weight
        self.conn_weight = conn_weight

        # BCE损失
        if use_bce:
            self.bce = nn.BCEWithLogitsLoss()

        # Dice损失
        if use_dice:
            self.dice = DiceLoss()

        # 拓扑损失
        if use_topo:
            self.topo = TopologyLoss()

        # 方向一致性损失
        if use_dir:
            self.dir_cons = DirectionalConsistencyLoss(direction=direction)

        # 连通性损失
        if use_conn:
            self.conn = ConnectivityLoss()

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W) 预测logits（如果use_bce=True）或概率（如果use_bce=False）
            target: (B, 1, H, W) GT掩码 [0-1]

        Returns:
            total_loss: 标量
            loss_dict: 各项损失的字典（用于记录）
        """
        total_loss = 0
        loss_dict = {}

        # BCE损失
        if self.use_bce:
            # print(f"target:{target.shape}, pred:{pred.shape}")
            loss_bce = self.bce(pred, target)
            total_loss += self.bce_weight * loss_bce
            loss_dict['bce'] = loss_bce.item()

            # 转为概率
            pred_prob = torch.sigmoid(pred)
        else:
            pred_prob = pred

        # Dice损失
        if self.use_dice:
            loss_dice = self.dice(pred_prob, target)
            total_loss += self.dice_weight * loss_dice
            loss_dict['dice'] = loss_dice.item()

        # 拓扑损失
        if self.use_topo:
            loss_topo = self.topo(pred_prob, target)
            total_loss += self.topo_weight * loss_topo
            loss_dict['topo'] = loss_topo.item()

        # 方向一致性损失
        if self.use_dir:
            loss_dir = self.dir_cons(pred_prob)
            total_loss += self.dir_weight * loss_dir
            loss_dict['dir'] = loss_dir.item()

        # 连通性损失
        if self.use_conn:
            loss_conn = self.conn(pred_prob, target)
            total_loss += self.conn_weight * loss_conn
            loss_dict['conn'] = loss_conn.item()

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class DiceLoss(nn.Module):
    """Dice损失"""
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W) 预测概率 [0-1]
            target: (B, 1, H, W) GT [0-1]
        """
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        return 1 - dice


# ==================== 测试代码 ====================

if __name__ == '__main__':
    print("=" * 60)
    print("连续性损失函数测试")
    print("=" * 60)

    # 创建测试数据
    B, C, H, W = 2, 1, 64, 64

    # 连续的条纹（GT）
    target = torch.zeros(B, C, H, W)
    target[:, :, :, 30:33] = 1  # 垂直条纹

    # 断裂的预测（模拟断裂）
    pred_broken = target.clone()
    pred_broken[:, :, 20:25, 30:33] = 0  # 在中间制造断裂

    # 连续的预测
    pred_continuous = target.clone()

    # 添加噪声
    pred_broken += torch.randn_like(pred_broken) * 0.1
    pred_continuous += torch.randn_like(pred_continuous) * 0.1

    pred_broken = pred_broken.clamp(0, 1)
    pred_continuous = pred_continuous.clamp(0, 1)

    # 测试各个损失
    print("\n1. Topology Loss:")
    topo_loss = TopologyLoss()
    loss_broken = topo_loss(pred_broken, target)
    loss_continuous = topo_loss(pred_continuous, target)
    print(f"   断裂预测: {loss_broken.item():.4f}")
    print(f"   连续预测: {loss_continuous.item():.4f}")
    print(f"   差异: {(loss_broken - loss_continuous).item():.4f} (断裂应该更高)")

    print("\n2. Directional Consistency Loss:")
    dir_loss = DirectionalConsistencyLoss(direction='vertical')
    loss_broken = dir_loss(pred_broken)
    loss_continuous = dir_loss(pred_continuous)
    print(f"   断裂预测: {loss_broken.item():.4f}")
    print(f"   连续预测: {loss_continuous.item():.4f}")
    print(f"   差异: {(loss_broken - loss_continuous).item():.4f} (断裂应该更高)")

    print("\n3. Stripe Continuity Loss (组合):")
    combined_loss = StripeContinuityLoss(
        use_bce=False,  # 输入已经是概率
        use_dice=True,
        use_topo=True,
        use_dir=True,
        direction='vertical'
    )

    total_broken, dict_broken = combined_loss(pred_broken, target)
    total_continuous, dict_continuous = combined_loss(pred_continuous, target)

    print(f"   断裂预测:")
    for k, v in dict_broken.items():
        print(f"     {k}: {v:.4f}")

    print(f"   连续预测:")
    for k, v in dict_continuous.items():
        print(f"     {k}: {v:.4f}")

    print(f"\n   总损失差异: {(total_broken - total_continuous).item():.4f}")
    print(f"   (断裂应该更高)")

    print("\n" + "=" * 60)
    print("✓ 测试完成!")
    print("=" * 60)
