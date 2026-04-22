"""
消融实验 A：去掉 DeepLayerShift（无移位操作）

消融目标：验证 DeepLayerShift 对模型性能的贡献
改动说明：
  - LightweightConv2d 中 use_shift 强制为 False（去掉 DeepLayerShift）
  - LightweightStripeConvBlock 中 use_shift 强制为 False
  - 其余所有结构与基线完全相同

对比基线：Custom_Symmetric_UNet_Lightweight_ImageFmt.py
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, trunc_normal_


# ==================== 基础模块（与基线相同）====================

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


# ==================== 消融A：移除 DeepLayerShift ====================
# DeepLayerShift 类完全移除，不再使用

class LightweightConv2d(nn.Module):
    """消融A：use_shift 始终为 False，无移位操作"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, use_shift=False):
        super().__init__()
        # 消融A：忽略 use_shift 参数，永远不使用移位
        self.shift = None
        self.conv = DepthwiseSeparableConv(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class LightweightStripeConvBlock(nn.Module):
    """消融A：use_shift 始终为 False，无移位操作"""
    def __init__(self, dim_in, dim_out, mlp_ratio=1.5, drop=0., drop_path=0.,
                 act_layer=nn.ReLU, use_shift=True):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim_in)
        # 消融A：忽略 use_shift 参数，永远不使用移位
        self.shift = None

        self.conv1 = DepthwiseSeparableConv(dim_in, dim_out, kernel_size=3, padding=1)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim_out)

        mlp_hidden_dim = int(dim_out * mlp_ratio)
        self.mlp_conv = nn.Sequential(
            nn.Conv2d(dim_out, mlp_hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mlp_hidden_dim),
            act_layer(inplace=True),
            nn.Dropout(drop),
            nn.Conv2d(mlp_hidden_dim, dim_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.Dropout(drop)
        )

        if dim_in != dim_out:
            self.proj = nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=False)
        else:
            self.proj = nn.Identity()

    def forward(self, x):
        # 消融A：无移位，直接进入卷积
        identity = self.proj(x)
        out = self.conv1(x)
        out = F.relu(out, inplace=True)
        out = identity + self.drop_path(out)

        identity = out
        out = self.mlp_conv(out)
        out = identity + self.drop_path(out)
        return out


# ==================== 以下模块与基线完全相同 ====================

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
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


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
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.traditional_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        fusion_channels = out_channels * 3
        self.channel_attention = ChannelAttention(fusion_channels, reduction=16)
        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _init_edge_kernels(self):
        kernel_1x7 = torch.tensor([[-1, -2, -3, 0, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 7)
        kernel_1x5 = torch.tensor([[-1, -2, 0, 2, 1]], dtype=torch.float32).view(1, 1, 1, 5)
        kernel_1x9 = torch.tensor([[-1, -2, -3, -4, 0, 4, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 9)
        channels_in = self.edge_conv_1x7.weight.shape[1]
        for i in range(self.edge_conv_1x7.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x7.weight.data[i, j] = kernel_1x7[0, 0]
        for i in range(self.edge_conv_1x5.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x5.weight.data[i, j] = kernel_1x5[0, 0]
        for i in range(self.edge_conv_1x9.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x9.weight.data[i, j] = kernel_1x9[0, 0]
        self.edge_conv_1x7.weight.requires_grad = False
        self.edge_conv_1x5.weight.requires_grad = False
        self.edge_conv_1x9.weight.requires_grad = False

    def forward(self, x):
        edge_features = torch.cat([
            self.edge_conv_1x7(x),
            self.edge_conv_1x5(x),
            self.edge_conv_1x9(x)
        ], dim=1)
        edge_features = F.relu(self.edge_bn(edge_features), inplace=True)
        micro_features = self.micro_conv(x)
        traditional_features = self.traditional_conv(x)
        combined = torch.cat([edge_features, micro_features, traditional_features], dim=1)
        combined = combined * self.channel_attention(combined)
        combined = combined * self.spatial_attention(combined)
        return self.fusion(combined)


class LightweightPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3):
        super().__init__()
        self.proj = DepthwiseSeparableConv(
            in_chans, in_chans, kernel_size=patch_size, stride=stride, padding=patch_size // 2
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.proj(x))


class LightweightPatchUpsample(nn.Module):
    def __init__(self, in_chans, scale_factor=2):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_chans, in_chans,
            kernel_size=scale_factor*2, stride=scale_factor, padding=scale_factor//2, bias=False
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.upsample(x))


# ==================== 消融A 主模型 ====================

class AblationA_NoShift(nn.Module):
    """
    消融A：去掉所有 DeepLayerShift
    验证：移位操作对捕获多尺度上下文的贡献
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

        self.patch_embed3 = LightweightPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[2])

        # 消融A：use_shift=False（原基线为 True）
        self.encoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[2], embed_dims[3], mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=False
        )])
        # self.norm4 = nn.BatchNorm2d(embed_dims[3])

        self.patch_embed4 = LightweightPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[3])

        # 消融A：use_shift=False
        self.encoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[3], embed_dims[4], mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=False
        )])
        self.encoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[4], mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=False
        )])
        # self.norm5 = nn.BatchNorm2d(embed_dims[4])

        # 解码器（消融A：同样 use_shift=False）
        self.decoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[4], mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=False
        )])
        self.decoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[4], embed_dims[3], mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=False
        )])
        # self.dnorm5 = nn.BatchNorm2d(embed_dims[3])

        self.patch_upsample4 = LightweightPatchUpsample(embed_dims[3], scale_factor=2)
        self.decoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            embed_dims[3], embed_dims[2], mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=False
        )])
        # self.dnorm4 = nn.BatchNorm2d(embed_dims[2])

        self.patch_upsample3 = LightweightPatchUpsample(embed_dims[2], scale_factor=2)
        self.decoder3 = LightweightConv2d(embed_dims[2], embed_dims[1], use_shift=False)
        self.dbn3 = nn.BatchNorm2d(embed_dims[1])
        self.decoder2 = LightweightConv2d(embed_dims[1], embed_dims[0], use_shift=False)
        self.dbn2 = nn.BatchNorm2d(embed_dims[0])
        self.decoder1 = LightweightConv2d(embed_dims[0], embed_dims[0], use_shift=False)
        self.dbn1 = nn.BatchNorm2d(embed_dims[0])

        self.edge_decoder = LightweightEdgeDecoder(embed_dims[0], out_channels=16)
        self.final = nn.Conv2d(16, num_classes, kernel_size=1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.ebn1(self.encoder1(x)), inplace=True)
        t1 = out
        out = F.max_pool2d(out, 2, 2)

        out = F.relu(self.ebn2(self.encoder2(out)), inplace=True)
        t2 = out
        out = F.max_pool2d(out, 2, 2)

        out = F.relu(self.ebn3(self.encoder3(out)), inplace=True)
        t3 = out
        out = self.patch_embed3(out)

        for blk in self.encoder_block1:
            out = blk(out)
        # out = self.norm4(out)
        t4 = out
        out = self.patch_embed4(out)

        for blk in self.encoder_block2_dim:
            out = blk(out)
        for blk in self.encoder_block2_same:
            out = blk(out)
        # out = self.norm5(out)

        for blk in self.decoder_block2_same:
            out = blk(out)
        for blk in self.decoder_block2_dim:
            out = blk(out)
        # out = self.dnorm5(out)

        out = self.patch_upsample4(out)
        out = out + t4
        for blk in self.decoder_block1:
            out = blk(out)
        # out = self.dnorm4(out)

        out = self.patch_upsample3(out)
        out = out + t3
        out = F.relu(self.dbn3(self.decoder3(out)), inplace=True)

        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t2
        out = F.relu(self.dbn2(self.decoder2(out)), inplace=True)

        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t1
        out = F.relu(self.dbn1(self.decoder1(out)), inplace=True)

        out = self.edge_decoder(out)
        return self.final(out)


if __name__ == '__main__':
    model = AblationA_NoShift(
        num_classes=1, input_channels=3,
        embed_dims=[24, 48, 96, 128, 192], img_size=224
    )
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    total = sum(p.numel() for p in model.parameters())
    print(f"[消融A - 无DeepLayerShift] 输出: {out.shape}, 参数量: {total:,}")
