"""
消融实验 B：去掉 LightweightEdgeDecoder，替换为简单3×3卷积解码头

消融目标：验证三支路边缘感知解码器（EdgeDecoder）的整体贡献
改动说明：
  - 移除 LightweightEdgeDecoder（三支路 + 注意力机制）
  - 替换为 SimpleDecoder：仅一层 3×3 Conv + BN + ReLU
  - 其余所有结构与基线完全相同

对比基线：Custom_Symmetric_UNet_Lightweight_ImageFmt.py
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, trunc_normal_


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
        return self.bn(self.pointwise(self.depthwise(x)))


class DeepLayerShift(nn.Module):
    def __init__(self, channels, shift_distance=4):
        super().__init__()
        self.channels = channels
        self.shift_dist = shift_distance

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 9
        d = self.shift_dist
        x1 = torch.roll(x[:, :c], shifts=-d, dims=2)
        x2 = torch.roll(x[:, c:2*c], shifts=-(d+1), dims=2)
        x3 = torch.roll(x[:, 2*c:3*c], shifts=d, dims=2)
        x4 = torch.roll(x[:, 3*c:4*c], shifts=(d+1), dims=2)
        x5 = torch.roll(x[:, 4*c:5*c], shifts=-d, dims=3)
        x6 = torch.roll(x[:, 5*c:6*c], shifts=d, dims=3)
        x7 = torch.roll(x[:, 6*c:7*c], shifts=(-d, -d), dims=(2, 3))
        x8 = torch.roll(x[:, 7*c:8*c], shifts=(d, d), dims=(2, 3))
        x9 = x[:, 8*c:]
        return torch.cat([x1, x2, x3, x4, x5, x6, x7, x8, x9], dim=1)


class LightweightConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, use_shift=False):
        super().__init__()
        self.shift = DeepLayerShift(in_channels) if use_shift else None
        self.conv = DepthwiseSeparableConv(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        return self.conv(x)


class LightweightStripeConvBlock(nn.Module):
    def __init__(self, dim_in, dim_out, mlp_ratio=1.5, drop=0., drop_path=0.,
                 act_layer=nn.ReLU, use_shift=True):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim_in)
        self.shift = DeepLayerShift(dim_in) if use_shift else None
        self.conv1 = DepthwiseSeparableConv(dim_in, dim_out, kernel_size=3, padding=1)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim_out)

        mlp_hidden_dim = int(dim_out * mlp_ratio)
        self.mlp_conv = nn.Sequential(
            nn.Conv2d(dim_out, mlp_hidden_dim, 1, bias=False),
            nn.BatchNorm2d(mlp_hidden_dim),
            act_layer(inplace=True),
            nn.Dropout(drop),
            nn.Conv2d(mlp_hidden_dim, dim_out, 1, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.Dropout(drop)
        )
        self.proj = nn.Conv2d(dim_in, dim_out, 1, bias=False) if dim_in != dim_out else nn.Identity()

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        identity = self.proj(x)
        out = F.relu(self.conv1(x), inplace=True)
        out = identity + self.drop_path(out)
        out = out + self.drop_path(self.mlp_conv(out))
        return out


class LightweightPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3):
        super().__init__()
        self.proj = DepthwiseSeparableConv(in_chans, in_chans, patch_size, stride, patch_size//2)
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.proj(x))


class LightweightPatchUpsample(nn.Module):
    def __init__(self, in_chans, scale_factor=2):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_chans, in_chans,
            kernel_size=scale_factor*2, stride=scale_factor,
            padding=scale_factor//2, bias=False
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        return self.norm(self.upsample(x))


# ==================== 消融B：简单解码头（替换 EdgeDecoder）====================

class SimpleDecoder(nn.Module):
    """
    消融B：用简单3×3卷积替代 LightweightEdgeDecoder。
    不含边缘检测支路、不含注意力机制，纯卷积映射。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# ==================== 消融B 主模型 ====================

class AblationB_SimpleEdgeDecoder(nn.Module):
    """
    消融B：去掉 LightweightEdgeDecoder，替换为简单3×3卷积
    验证：边缘感知解码器（三支路+注意力）的整体贡献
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

        # 消融B：简单解码头替换 LightweightEdgeDecoder
        self.edge_decoder = SimpleDecoder(in_channels=embed_dims[0], out_channels=16)
        self.final = nn.Conv2d(16, num_classes, kernel_size=1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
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
    model = AblationB_SimpleEdgeDecoder(
        num_classes=1, input_channels=3,
        embed_dims=[24, 48, 96, 128, 192], img_size=224
    )
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    total = sum(p.numel() for p in model.parameters())
    print(f"[消融B - SimpleEdgeDecoder] 输出: {out.shape}, 参数量: {total:,}")
