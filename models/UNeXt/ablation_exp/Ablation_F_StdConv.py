"""
消融实验 F：将 DepthwiseSeparableConv（DSConv）替换为标准 Conv2d

消融目标：验证深度可分离卷积设计的轻量化收益与精度代价之间的权衡
改动说明：
  - DepthwiseSeparableConv → 标准 nn.Conv2d（3×3）
  - 参数量和计算量会显著增大
  - 其余所有结构与基线完全相同

对比基线：Custom_Symmetric_UNet_Lightweight_ImageFmt.py
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, trunc_normal_


# ==================== 消融F：标准卷积替换 DSConv ====================

class StandardConv(nn.Module):
    """消融F：标准3×3卷积（替换 DepthwiseSeparableConv）"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class DeepLayerShift(nn.Module):
    def __init__(self, channels, shift_distance=4):
        super().__init__()
        self.channels = channels
        self.shift_dist = shift_distance

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 9
        d = self.shift_dist
        return torch.cat([
            torch.roll(x[:, :c], -d, 2), torch.roll(x[:, c:2*c], -(d+1), 2),
            torch.roll(x[:, 2*c:3*c], d, 2), torch.roll(x[:, 3*c:4*c], d+1, 2),
            torch.roll(x[:, 4*c:5*c], -d, 3), torch.roll(x[:, 5*c:6*c], d, 3),
            torch.roll(x[:, 6*c:7*c], (-d, -d), (2, 3)),
            torch.roll(x[:, 7*c:8*c], (d, d), (2, 3)),
            x[:, 8*c:]
        ], dim=1)


class LightweightConv2d(nn.Module):
    """消融F：内部使用 StandardConv 替代 DepthwiseSeparableConv"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, use_shift=False):
        super().__init__()
        self.shift = DeepLayerShift(in_channels) if use_shift else None
        # 消融F：使用标准卷积
        self.conv = StandardConv(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        return self.conv(x)


class LightweightStripeConvBlock(nn.Module):
    """消融F：内部使用 StandardConv 替代 DepthwiseSeparableConv"""
    def __init__(self, dim_in, dim_out, mlp_ratio=1.5, drop=0., drop_path=0.,
                 act_layer=nn.ReLU, use_shift=True):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim_in)
        self.shift = DeepLayerShift(dim_in) if use_shift else None
        # 消融F：使用标准卷积
        self.conv1 = StandardConv(dim_in, dim_out, 3, 1, 1)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden = int(dim_out * mlp_ratio)
        self.mlp_conv = nn.Sequential(
            nn.Conv2d(dim_out, mlp_hidden, 1, bias=False), nn.BatchNorm2d(mlp_hidden),
            act_layer(inplace=True), nn.Dropout(drop),
            nn.Conv2d(mlp_hidden, dim_out, 1, bias=False), nn.BatchNorm2d(dim_out),
            nn.Dropout(drop)
        )
        self.proj = nn.Conv2d(dim_in, dim_out, 1, bias=False) if dim_in != dim_out else nn.Identity()

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        identity = self.proj(x)
        out = identity + self.drop_path(F.relu(self.conv1(x), inplace=True))
        return out + self.drop_path(self.mlp_conv(out))


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class LightweightEdgeDecoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        edge_ch1 = out_channels // 3
        edge_ch2 = out_channels // 3
        edge_ch3 = out_channels - edge_ch1 - edge_ch2
        self.edge_conv_1x7 = nn.Conv2d(in_channels, edge_ch1, (1, 7), padding=(0, 3), bias=False)
        self.edge_conv_1x5 = nn.Conv2d(in_channels, edge_ch2, (1, 5), padding=(0, 2), bias=False)
        self.edge_conv_1x9 = nn.Conv2d(in_channels, edge_ch3, (1, 9), padding=(0, 4), bias=False)
        self._init_edge_kernels()
        self.edge_bn = nn.BatchNorm2d(out_channels)
        self.micro_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
        self.traditional_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
        fusion_channels = out_channels * 3
        self.channel_attention = ChannelAttention(fusion_channels, reduction=16)
        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )

    def _init_edge_kernels(self):
        k7 = torch.tensor([[-1, -2, -3, 0, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 7)
        k5 = torch.tensor([[-1, -2, 0, 2, 1]], dtype=torch.float32).view(1, 1, 1, 5)
        k9 = torch.tensor([[-1, -2, -3, -4, 0, 4, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 9)
        ch = self.edge_conv_1x7.weight.shape[1]
        for i in range(self.edge_conv_1x7.weight.shape[0]):
            for j in range(ch):
                self.edge_conv_1x7.weight.data[i, j] = k7[0, 0]
        for i in range(self.edge_conv_1x5.weight.shape[0]):
            for j in range(ch):
                self.edge_conv_1x5.weight.data[i, j] = k5[0, 0]
        for i in range(self.edge_conv_1x9.weight.shape[0]):
            for j in range(ch):
                self.edge_conv_1x9.weight.data[i, j] = k9[0, 0]
        self.edge_conv_1x7.weight.requires_grad = False
        self.edge_conv_1x5.weight.requires_grad = False
        self.edge_conv_1x9.weight.requires_grad = False

    def forward(self, x):
        edge_features = F.relu(self.edge_bn(torch.cat([
            self.edge_conv_1x7(x), self.edge_conv_1x5(x), self.edge_conv_1x9(x)
        ], dim=1)), inplace=True)
        micro_features = self.micro_conv(x)
        traditional_features = self.traditional_conv(x)
        combined = torch.cat([edge_features, micro_features, traditional_features], dim=1)
        combined = combined * self.channel_attention(combined)
        combined = combined * self.spatial_attention(combined)
        return self.fusion(combined)


class LightweightPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3):
        super().__init__()
        # 消融F：PatchEmbed 也使用标准卷积（保持功能一致）
        self.proj = StandardConv(in_chans, in_chans, patch_size, stride, patch_size//2)
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.proj(x))


class LightweightPatchUpsample(nn.Module):
    def __init__(self, in_chans, scale_factor=2):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_chans, in_chans, scale_factor*2, scale_factor, scale_factor//2, bias=False
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.upsample(x))


# ==================== 消融F 主模型 ====================

class AblationF_StdConv(nn.Module):
    """
    消融F：所有 DSConv 替换为标准 Conv2d（参数量/FLOPs 显著增大）
    验证：DSConv 轻量化设计的精度损失/收益
    """
    def __init__(self, num_classes=1, input_channels=3,
                 embed_dims=[32, 64, 128, 160, 256],
                 img_size=224, drop_rate=0., drop_path_rate=0.1):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 4)]

        self.encoder1 = LightweightConv2d(input_channels, embed_dims[0], use_shift=False)
        self.ebn1 = nn.BatchNorm2d(embed_dims[0])
        self.encoder2 = LightweightConv2d(embed_dims[0], embed_dims[1], use_shift=False)
        self.ebn2 = nn.BatchNorm2d(embed_dims[1])
        self.encoder3 = LightweightConv2d(embed_dims[1], embed_dims[2], use_shift=False)
        self.ebn3 = nn.BatchNorm2d(embed_dims[2])

        self.patch_embed3 = LightweightPatchEmbed(3, 2, embed_dims[2])
        self.encoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[2], embed_dims[3], 1.5, drop_rate, dpr[0], use_shift=True
        )])
        # self.norm4 = nn.BatchNorm2d(embed_dims[3])
        self.patch_embed4 = LightweightPatchEmbed(3, 2, embed_dims[3])
        self.encoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[3], embed_dims[4], 1.5, drop_rate, dpr[1], use_shift=True
        )])
        self.encoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[4], 2.0, drop_rate, dpr[2], use_shift=True
        )])
        # self.norm5 = nn.BatchNorm2d(embed_dims[4])

        self.decoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[4], 2.0, drop_rate, dpr[2], use_shift=True
        )])
        self.decoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[3], 1.5, drop_rate, dpr[1], use_shift=True
        )])
        # self.dnorm5 = nn.BatchNorm2d(embed_dims[3])

        self.patch_upsample4 = LightweightPatchUpsample(embed_dims[3], 2)
        self.decoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[3], embed_dims[2], 1.5, drop_rate, dpr[0], use_shift=True
        )])
        # self.dnorm4 = nn.BatchNorm2d(embed_dims[2])

        self.patch_upsample3 = LightweightPatchUpsample(embed_dims[2], 2)
        self.decoder3 = LightweightConv2d(embed_dims[2], embed_dims[1], use_shift=False)
        self.dbn3 = nn.BatchNorm2d(embed_dims[1])
        self.decoder2 = LightweightConv2d(embed_dims[1], embed_dims[0], use_shift=False)
        self.dbn2 = nn.BatchNorm2d(embed_dims[0])
        self.decoder1 = LightweightConv2d(embed_dims[0], embed_dims[0], use_shift=False)
        self.dbn1 = nn.BatchNorm2d(embed_dims[0])

        self.edge_decoder = LightweightEdgeDecoder(embed_dims[0], out_channels=16)
        self.final = nn.Conv2d(16, num_classes, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.ebn1(self.encoder1(x)), inplace=True)
        t1 = out; out = F.max_pool2d(out, 2, 2)
        out = F.relu(self.ebn2(self.encoder2(out)), inplace=True)
        t2 = out; out = F.max_pool2d(out, 2, 2)
        out = F.relu(self.ebn3(self.encoder3(out)), inplace=True)
        t3 = out; out = self.patch_embed3(out)
        for blk in self.encoder_block1: out = blk(out)
        t4 = out; out = self.patch_embed4(out)
        for blk in self.encoder_block2_dim: out = blk(out)
        for blk in self.encoder_block2_same: out = blk(out)
        # out = self.norm5(out)
        for blk in self.decoder_block2_same: out = blk(out)
        for blk in self.decoder_block2_dim: out = blk(out)
        # out = self.dnorm5(out)
        out = self.patch_upsample4(out); out = out + t4
        for blk in self.decoder_block1: out = blk(out)
        # out = self.dnorm4(out)
        out = self.patch_upsample3(out); out = out + t3
        out = F.relu(self.dbn3(self.decoder3(out)), inplace=True)
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t2; out = F.relu(self.dbn2(self.decoder2(out)), inplace=True)
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t1; out = F.relu(self.dbn1(self.decoder1(out)), inplace=True)
        out = self.edge_decoder(out)
        return self.final(out)


if __name__ == '__main__':
    model = AblationF_StdConv(
        num_classes=1, input_channels=3,
        embed_dims=[24, 48, 96, 128, 192], img_size=224
    )
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    total = sum(p.numel() for p in model.parameters())
    print(f"[消融F - 标准Conv2d] 输出: {out.shape}, 参数量: {total:,}")
