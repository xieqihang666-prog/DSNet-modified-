import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, resnet34, resnet18
from torchvision.models.resnet import ResNet50_Weights, ResNet34_Weights, ResNet18_Weights

__all__ = ['Deepxqh']


class StripeAwareSpatialShift(nn.Module):
    """条纹感知空间移位模块 - 专门针对细长激光条纹设计"""
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 10

        # 垂直方向多尺度（条纹通常是垂直/近垂直的）
        x1 = torch.roll(x[:, :c, :, :], shifts=-1, dims=2)      # 上1
        x2 = torch.roll(x[:, c:2*c, :, :], shifts=-2, dims=2)   # 上2
        x3 = torch.roll(x[:, 2*c:3*c, :, :], shifts=-4, dims=2) # 上4（远距离）
        x4 = torch.roll(x[:, 3*c:4*c, :, :], shifts=1, dims=2)  # 下1
        x5 = torch.roll(x[:, 4*c:5*c, :, :], shifts=2, dims=2)  # 下2

        # 水平方向（捕获条纹宽度变化）
        x6 = torch.roll(x[:, 5*c:6*c, :, :], shifts=-1, dims=3) # 左1
        x7 = torch.roll(x[:, 6*c:7*c, :, :], shifts=1, dims=3)  # 右1

        # 对角线（捕获条纹弯曲）
        x8 = torch.roll(x[:, 7*c:8*c, :, :], shifts=(-1, -1), dims=(2, 3))
        x9 = torch.roll(x[:, 8*c:9*c, :, :], shifts=(-1, 1), dims=(2, 3))

        # 保持原始
        x10 = x[:, 9*c:, :, :]

        return torch.cat([x1, x2, x3, x4, x5, x6, x7, x8, x9, x10], dim=1)


class StripeEnhancedBlock(nn.Module):
    """条纹增强模块：结合条纹感知移位和通道注意力"""
    def __init__(self, in_channels, out_channels, reduction=4):
        super().__init__()
        self.shift = StripeAwareSpatialShift(in_channels)

        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

        # 特征融合
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 条纹感知移位
        shifted = self.shift(x)

        # 通道注意力
        b, c, _, _ = shifted.size()
        y = self.avg_pool(shifted).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        attended = shifted * y.expand_as(shifted)

        # 残差连接
        out = self.conv(attended) + self.conv(x) if attended.shape == x.shape else self.conv(attended)
        return out


# ==================== 改进的ASPP模块 ====================

class StripeDilatedConv(nn.Module):
    """条纹感知空洞卷积 - 使用各向异性卷积核"""
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        # 标准3x3空洞卷积
        self.conv_standard = nn.Conv2d(
            in_channels, out_channels // 3, 3,
            padding=dilation, dilation=dilation, bias=False
        )

        # 垂直方向卷积 (1x3) - 捕获条纹宽度
        self.conv_vertical = nn.Conv2d(
            in_channels, out_channels // 3, (1, 3),
            padding=(0, dilation), dilation=(1, dilation), bias=False
        )

        # 水平方向卷积 (3x1) - 捕获条纹长度/连续性
        self.conv_horizontal = nn.Conv2d(
            in_channels, out_channels - 2 * (out_channels // 3), (3, 1),
            padding=(dilation, 0), dilation=(dilation, 1), bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv_standard(x)
        x2 = self.conv_vertical(x)
        x3 = self.conv_horizontal(x)
        x = torch.cat([x1, x2, x3], dim=1)
        x = self.bn(x)
        return self.relu(x)


class StripeContextModule(nn.Module):
    """条纹上下文模块 - 捕获条纹的长程依赖"""
    def __init__(self, in_channels, out_channels):
        super().__init__()

        # 垂直方向strip pooling（捕获整条条纹）
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # H x 1
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 1 x W

        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True)
        )

        self.conv_w = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True)
        )

        self.conv_fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        _, _, H, W = x.size()

        # 水平strip pooling
        x_h = self.pool_h(x)  # [B, C, H, 1]
        x_h = self.conv_h(x_h)
        x_h = F.interpolate(x_h, size=(H, W), mode='bilinear', align_corners=True)

        # 垂直strip pooling
        x_w = self.pool_w(x)  # [B, C, 1, W]
        x_w = self.conv_w(x_w)
        x_w = F.interpolate(x_w, size=(H, W), mode='bilinear', align_corners=True)

        # 融合
        x = torch.cat([x_h, x_w], dim=1)
        x = self.conv_fusion(x)

        return x


class StripeASPP(nn.Module):
    """
    条纹感知ASPP模块 - 针对激光焊缝条纹优化

    改进点:
    1. 各向异性卷积分支 - 使用1xK和Kx1卷积捕获条纹方向性
    2. 更细粒度的空洞率 - [1, 2, 4, 8] 适合细长条纹
    3. Strip Pooling分支 - 捕获条纹的长程连续性
    4. 条纹感知移位增强
    """
    def __init__(self, in_channels, out_channels=256):
        super().__init__()

        # 使用更细粒度的空洞率，适合细长条纹
        dilations = [1, 2, 4, 8]

        # 1x1卷积分支
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 条纹感知空洞卷积分支（各向异性）
        self.aspp2 = StripeDilatedConv(in_channels, out_channels, dilations[1])
        self.aspp3 = StripeDilatedConv(in_channels, out_channels, dilations[2])
        self.aspp4 = StripeDilatedConv(in_channels, out_channels, dilations[3])

        # Strip Pooling分支 - 捕获条纹长程依赖
        self.stripe_context = StripeContextModule(in_channels, out_channels)

        # 全局平均池化分支
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 条纹感知移位增强
        # self.stripe_shift = StripeAwareSpatialShift(out_channels * 6)

        # 通道注意力（选择重要的分支）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * 6, out_channels * 6 // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * 6 // 4, out_channels * 6, 1, bias=False),
            nn.Sigmoid()
        )

        # 融合所有分支
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(out_channels * 6, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        size = x.size()[2:]

        # 各分支处理
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.stripe_context(x)
        x6 = self.global_avg_pool(x)
        x6 = F.interpolate(x6, size=size, mode='bilinear', align_corners=True)

        # 拼接所有分支
        x = torch.cat([x1, x2, x3, x4, x5, x6], dim=1)

        # 条纹感知移位
        # x = self.stripe_shift(x)

        # 通道注意力
        attn = self.channel_attention(x)
        x = x * attn

        # 融合
        x = self.conv_fusion(x)
        x = self.dropout(x)

        return x


class Decoder(nn.Module):
    """解码器模块"""
    def __init__(self, low_level_channels, num_classes):
        super().__init__()

        # 低层特征处理
        self.conv1 = nn.Conv2d(low_level_channels, 48, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU(inplace=True)

        # 条纹增强模块 - 在解码器中加入
        self.stripe_enhance = StripeEnhancedBlock(256 + 48, 256)

        # 最终卷积
        self.last_conv = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, x, low_level_feat):
        low_level_feat = self.conv1(low_level_feat)
        low_level_feat = self.bn1(low_level_feat)
        low_level_feat = self.relu(low_level_feat)

        x = F.interpolate(x, size=low_level_feat.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat((x, low_level_feat), dim=1)

        # 条纹增强
        x = self.stripe_enhance(x)

        x = self.last_conv(x)
        return x


class Deepxqh(nn.Module):
    """
    Deepxqh: DeepLabV3Plus + 条纹感知移位模块 + 改进ASPP
    专门针对激光焊缝条纹分割优化
    """
    def __init__(self, num_classes=1, backbone='resnet50', pretrained=True):
        super().__init__()

        # 选择backbone
        if backbone == 'resnet50':
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            low_level_channels = 256
            high_level_channels = 2048
        elif backbone == 'resnet34':
            resnet = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            low_level_channels = 64
            high_level_channels = 512
        else:  # resnet18
            resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            low_level_channels = 64
            high_level_channels = 512

        # Encoder - 使用ResNet作为backbone
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 1/4
        self.layer2 = resnet.layer2  # 1/8
        self.layer3 = resnet.layer3  # 1/16
        self.layer4 = resnet.layer4  # 1/16 (使用空洞卷积)

        # 修改layer4使用空洞卷积
        self._modify_layer4_dilation()

        # 在高层特征后加入条纹增强
        self.stripe_enhance_high = StripeEnhancedBlock(high_level_channels, high_level_channels)

        # 改进的ASPP模块 - 条纹感知
        self.aspp = StripeASPP(high_level_channels, 256)

        # 解码器
        self.decoder = Decoder(low_level_channels, num_classes)

        # 初始化新增模块的权重
        self._init_weight()

    def _modify_layer4_dilation(self):
        """修改layer4使用空洞卷积，保持分辨率"""
        for m in self.layer4.modules():
            if isinstance(m, nn.Conv2d):
                if m.stride == (2, 2):
                    m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (2, 2)
                    m.padding = (2, 2)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Encoder
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        low_level_feat = x  # 保存低层特征用于skip connection

        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 条纹增强
        x = self.stripe_enhance_high(x)

        # ASPP
        x = self.aspp(x)

        # Decoder
        x = self.decoder(x, low_level_feat)

        # 上采样到原始尺寸
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)

        return x


# ==================== 损失函数 ====================

class DiceLoss(nn.Module):
    """Dice Loss - 适合类别不平衡"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """组合损失：BCE + Dice + Focal"""
    def __init__(self, bce_weight=0.3, dice_weight=0.4, focal_weight=0.3):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss()

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        focal_loss = self.focal(pred, target)

        return (self.bce_weight * bce_loss +
                self.dice_weight * dice_loss +
                self.focal_weight * focal_loss)


# ==================== 测试代码 ====================

if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Deepxqh(num_classes=1, backbone='resnet50', pretrained=True)
    model = model.to(device)

    # 测试前向传播
    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
