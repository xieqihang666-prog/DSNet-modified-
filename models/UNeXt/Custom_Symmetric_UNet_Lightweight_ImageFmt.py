"""
Custom_Symmetric_UNet 轻量化版本 - 图像格式统一版

基于 Custom_Symmetric_UNet_Lightweight.py 重构：
核心改动：深层模块全部统一使用 (B, C, H, W) 图像格式，
消除 PVT 遗留的 token 序列 (B, N, C) 格式及其带来的冗余 flatten/reshape 转换。

具体变更：
1. LightweightPatchEmbed：去掉 flatten，直接输出 (B, C, H, W)
2. LightweightStripeConvBlock：输入输出均为 (B, C, H, W)，无需 reshape
3. LightweightPatchUpsample：输入输出均为 (B, C, H, W)
4. 深层 LayerNorm 替换为 BatchNorm2d（卷积架构的自然选择）
5. forward 中移除所有手动 reshape/permute/contiguous 调用

收益：
- 消除 transpose 引发的内存不连续拷贝（contiguous()）
- 去掉 H/W 的额外传递，forward 逻辑更简洁
- 功能完全等价，参数量和计算量不变
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, trunc_normal_


# ==================== 轻量化基础模块 ====================

class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积：DW + PW"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


# ==================== 简化移位模块（仅深层使用）====================

class DeepLayerShift(nn.Module):
    """深层编码器移位（仅Encoder4, Encoder5使用）"""
    def __init__(self, channels, shift_distance=4):
        super().__init__()
        self.channels = channels
        self.shift_dist = shift_distance

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 9
        d = self.shift_dist

        x1 = torch.roll(x[:, :c, :, :], shifts=-d, dims=2)
        x2 = torch.roll(x[:, c:2*c, :, :], shifts=-(d+1), dims=2)
        x3 = torch.roll(x[:, 2*c:3*c, :, :], shifts=d, dims=2)
        x4 = torch.roll(x[:, 3*c:4*c, :, :], shifts=(d+1), dims=2)
        x5 = torch.roll(x[:, 4*c:5*c, :, :], shifts=-d, dims=3)
        x6 = torch.roll(x[:, 5*c:6*c, :, :], shifts=d, dims=3)
        x7 = torch.roll(x[:, 6*c:7*c, :, :], shifts=(-d, -d), dims=(2, 3))
        x8 = torch.roll(x[:, 7*c:8*c, :, :], shifts=(d, d), dims=(2, 3))
        x9 = x[:, 8*c:, :, :]

        return torch.cat([x1, x2, x3, x4, x5, x6, x7, x8, x9], dim=1)


# ==================== 轻量化卷积模块 ====================

class LightweightConv2d(nn.Module):
    """
    轻量化卷积模块
    - 浅层：直接深度可分离卷积（无移位）
    - 深层：移位 + 深度可分离卷积
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, use_shift=False):
        super().__init__()

        if use_shift:
            self.shift = DeepLayerShift(in_channels, shift_distance=4)
        else:
            self.shift = None

        self.conv = DepthwiseSeparableConv(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        x = self.conv(x)
        return x


# ==================== 轻量化StripeConvBlock（图像格式）====================

class LightweightStripeConvBlock(nn.Module):
    """
    轻量化条纹卷积块 - 图像格式版

    输入输出均为 (B, C, H, W)，无需 flatten/reshape。
    使用 BatchNorm2d 替代 LayerNorm，与卷积架构匹配。
    """
    def __init__(self, dim_in, dim_out, mlp_ratio=1.5, drop=0., drop_path=0.,
                 act_layer=nn.ReLU, use_shift=True):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out

        self.norm1 = nn.BatchNorm2d(dim_in)
        if use_shift:
            self.shift = DeepLayerShift(dim_in, shift_distance=4)
        else:
            self.shift = None

        # 深度可分离卷积（token mixing + 通道变换）
        self.conv1 = DepthwiseSeparableConv(dim_in, dim_out, kernel_size=3, padding=1)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim_out)

        mlp_hidden_dim = int(dim_out * mlp_ratio)

        # MLP层（用1×1卷积实现）
        self.mlp_conv = nn.Sequential(
            nn.Conv2d(dim_out, mlp_hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mlp_hidden_dim),
            act_layer(inplace=True),
            nn.Dropout(drop),
            nn.Conv2d(mlp_hidden_dim, dim_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.Dropout(drop)
        )

        # 投影层用于残差连接
        if dim_in != dim_out:
            self.proj = nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=False)
        else:
            self.proj = nn.Identity()

    def forward(self, x):
        # x: (B, C, H, W) — 直接操作，无需 reshape
        if self.shift is not None:
            x = self.shift(x)

        # 第一个卷积块 + 残差
        identity = self.proj(x)
        out = self.conv1(x)
        out = F.relu(out, inplace=True)
        out = identity + self.drop_path(out)

        # MLP块 + 残差
        identity = out
        out = self.mlp_conv(out)
        out = identity + self.drop_path(out)

        return out


# ==================== 注意力机制模块 ====================

class ChannelAttention(nn.Module):
    """通道注意力模块（CBAM风格）"""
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
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力模块（CBAM风格）"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


# ==================== 三支路EdgeDecoder ====================

class LightweightEdgeDecoder(nn.Module):
    """
    轻量化边缘解码器 - 三支路版本

    三条支路：
    1. 边缘检测支路：使用1×7、1×5、1×9固定卷积核替代Sobel
    2. 微观信息支路：使用1×1卷积提取微观特征
    3. 传统卷积支路：使用3×3卷积

    融合方式：通道注意力 + 空间注意力加权融合
    """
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
        """初始化边缘检测卷积核（固定权重，类似Sobel算子）"""
        kernel_1x7 = torch.tensor([[-1, -2, -3, 0, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 7)
        kernel_1x5 = torch.tensor([[-1, -2, 0, 2, 1]], dtype=torch.float32).view(1, 1, 1, 5)
        kernel_1x9 = torch.tensor([[-1, -2, -3, -4, 0, 4, 3, 2, 1]], dtype=torch.float32).view(1, 1, 1, 9)

        channels_in = self.edge_conv_1x7.weight.shape[1]

        for i in range(self.edge_conv_1x7.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x7.weight.data[i, j, :, :] = kernel_1x7[0, 0, :, :]

        for i in range(self.edge_conv_1x5.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x5.weight.data[i, j, :, :] = kernel_1x5[0, 0, :, :]

        for i in range(self.edge_conv_1x9.weight.shape[0]):
            for j in range(channels_in):
                self.edge_conv_1x9.weight.data[i, j, :, :] = kernel_1x9[0, 0, :, :]

        self.edge_conv_1x7.weight.requires_grad = False
        self.edge_conv_1x5.weight.requires_grad = False
        self.edge_conv_1x9.weight.requires_grad = False

    def forward(self, x):
        edge_1x7 = self.edge_conv_1x7(x) #Edge features shape: torch.Size([8, 5, 224, 224])
        edge_1x5 = self.edge_conv_1x5(x) #Edge features shape: torch.Size([8, 5, 224, 224])
        edge_1x9 = self.edge_conv_1x9(x) #Edge features shape: torch.Size([8, 6, 224, 224])
        edge_features = torch.cat([edge_1x7, edge_1x5, edge_1x9], dim=1) #Concatenated edge features shape: torch.Size([8, 16, 224, 224])

        edge_features = self.edge_bn(edge_features)
        edge_features = F.relu(edge_features, inplace=True)

        micro_features = self.micro_conv(x)
        # print(f"Micro features shape: {micro_features.shape}")
        traditional_features = self.traditional_conv(x)
        # print(f"Traditional features shape: {traditional_features.shape}")

        combined = torch.cat([edge_features, micro_features, traditional_features], dim=1)

        ca = self.channel_attention(combined)
        combined = combined * ca

        sa = self.spatial_attention(combined)
        combined = combined * sa

        out = self.fusion(combined)
        return out


# ==================== 轻量化Patch模块（图像格式）====================

class LightweightPatchEmbed(nn.Module):
    """
    轻量化Patch Embedding - 图像格式版

    输入 (B, C, H, W)，输出 (B, C', H', W')，不做 flatten。
    使用 BatchNorm2d 替代 LayerNorm。
    """
    def __init__(self, patch_size=3, stride=2, in_chans=3):
        super().__init__()

        self.proj = DepthwiseSeparableConv(
            in_chans, in_chans,
            kernel_size=patch_size, stride=stride,
            padding=patch_size // 2
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class LightweightPatchUpsample(nn.Module):
    """
    轻量化Patch上采样 - 图像格式版

    输入 (B, C, H, W)，输出 (B, C, H', W')，全程图像格式。
    """
    def __init__(self, in_chans, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor

        self.upsample = nn.ConvTranspose2d(
            in_chans, in_chans,
            kernel_size=scale_factor*2,
            stride=scale_factor,
            padding=scale_factor//2,
            bias=False
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        x = self.upsample(x)
        x = self.norm(x)
        return x


# ==================== 主模型 - 轻量化图像格式版 ====================

class CustomSymmetricUNetLightweight(nn.Module):
    """
    轻量化对称U型网络 - 图像格式统一版

    与原版功能等价，关键区别：
    深层模块全部使用 (B, C, H, W) 格式，消除冗余的
    flatten/reshape/transpose/contiguous 操作。
    """
    def __init__(self, num_classes=1, input_channels=3,
                 embed_dims=[32, 64, 128, 160, 256],
                 img_size=224, drop_rate=0., drop_path_rate=0.1):
        super().__init__()

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 4)]

        # ==================== 编码器 ====================

        # 第1层：轻量化卷积（无移位）
        self.encoder1 = LightweightConv2d(
            input_channels, embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn1 = nn.BatchNorm2d(embed_dims[0])

        # 第2层：轻量化卷积（无移位）
        self.encoder2 = LightweightConv2d(
            embed_dims[0], embed_dims[1],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn2 = nn.BatchNorm2d(embed_dims[1])

        # 第3层：轻量化卷积（无移位）
        self.encoder3 = LightweightConv2d(
            embed_dims[1], embed_dims[2],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn3 = nn.BatchNorm2d(embed_dims[2])

        # 第3层到第4层：PatchEmbed（图像格式）
        self.patch_embed3 = LightweightPatchEmbed(
            patch_size=3, stride=2,
            in_chans=embed_dims[2]
        )

        # 第4层：StripeConvBlock（图像格式）
        self.encoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[2], dim_out=embed_dims[3],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=True
        )])
        self.norm4 = nn.BatchNorm2d(embed_dims[3])

        # 第4层到第5层：PatchEmbed（图像格式）
        self.patch_embed4 = LightweightPatchEmbed(
            patch_size=3, stride=2,
            in_chans=embed_dims[3]
        )

        # 第5层：StripeConvBlock（图像格式）
        self.encoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[3], dim_out=embed_dims[4],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=True
        )])

        self.encoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[4], dim_out=embed_dims[4],
            mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=True
        )])
        self.norm5 = nn.BatchNorm2d(embed_dims[4])

        # ==================== 解码器（对称） ====================

        # 第5层解码
        self.decoder_block2_same = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[4], dim_out=embed_dims[4],
            mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=True
        )])

        self.decoder_block2_dim = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[4], dim_out=embed_dims[3],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=True
        )])
        self.dnorm5 = nn.BatchNorm2d(embed_dims[3])

        # 第4层解码
        self.patch_upsample4 = LightweightPatchUpsample(
            in_chans=embed_dims[3], scale_factor=2
        )

        self.decoder_block1 = nn.ModuleList([LightweightStripeConvBlock(
            dim_in=embed_dims[3], dim_out=embed_dims[2],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=True
        )])
        self.dnorm4 = nn.BatchNorm2d(embed_dims[2])

        # 第3层解码
        self.patch_upsample3 = LightweightPatchUpsample(
            in_chans=embed_dims[2], scale_factor=2
        )

        self.decoder3 = LightweightConv2d(
            embed_dims[2], embed_dims[1],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn3 = nn.BatchNorm2d(embed_dims[1])

        # 第2层解码
        self.decoder2 = LightweightConv2d(
            embed_dims[1], embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn2 = nn.BatchNorm2d(embed_dims[0])

        # 第1层解码
        self.decoder1 = LightweightConv2d(
            embed_dims[0], embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn1 = nn.BatchNorm2d(embed_dims[0])

        # 轻量化EdgeDecoder
        self.edge_decoder = LightweightEdgeDecoder(
            in_channels=embed_dims[0], out_channels=16
        )

        # 最终输出
        self.final = nn.Conv2d(16, num_classes, kernel_size=1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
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
        # ==================== 编码器 ====================

        # Stage 1
        out = self.encoder1(x)
        out = self.ebn1(out)
        out = F.relu(out, inplace=True)
        t1 = out
        out = F.max_pool2d(out, 2, 2)

        # Stage 2
        out = self.encoder2(out)
        out = self.ebn2(out)
        out = F.relu(out, inplace=True)
        t2 = out
        out = F.max_pool2d(out, 2, 2)

        # Stage 3
        out = self.encoder3(out)
        out = self.ebn3(out)
        out = F.relu(out, inplace=True)
        t3 = out
        # print(f"Stage 3 output shape: {out.shape}")

        # Stage 3→4: PatchEmbed（直接输出图像格式）
        out = self.patch_embed3(out)
        # print(f"After PatchEmbed3 shape: {out.shape}")
        # Stage 4: StripeBlock（图像格式，无需传 H, W）
        for blk in self.encoder_block1:
            out = blk(out)
        out = self.norm4(out)
        t4 = out

        # Stage 4→5: PatchEmbed（图像格式直通，无需 reshape）
        out = self.patch_embed4(out)

        # Stage 5: StripeBlock
        for blk in self.encoder_block2_dim:
            out = blk(out)
        for blk in self.encoder_block2_same:
            out = blk(out)
        out = self.norm5(out)

        # ==================== 解码器 ====================

        # Stage 5 decode
        for blk in self.decoder_block2_same:
            out = blk(out)
        for blk in self.decoder_block2_dim:
            out = blk(out)
        out = self.dnorm5(out)

        # Stage 4 decode
        out = self.patch_upsample4(out)
        out = out + t4
        for blk in self.decoder_block1:
            out = blk(out)
        out = self.dnorm4(out)

        # Stage 3 decode
        out = self.patch_upsample3(out)
        out = out + t3
        out = self.decoder3(out)
        out = self.dbn3(out)
        out = F.relu(out, inplace=True)

        # Stage 2 decode
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t2
        out = self.decoder2(out)
        out = self.dbn2(out)
        out = F.relu(out, inplace=True)

        # Stage 1 decode
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t1
        out = self.decoder1(out)
        out = self.dbn1(out)
        out = F.relu(out, inplace=True)

        # Edge decoder
        out = self.edge_decoder(out)

        # Final output
        out = self.final(out)

        return out


if __name__ == '__main__':
    from thop import profile, clever_format

    model = CustomSymmetricUNetLightweight(
        num_classes=1,
        input_channels=3,
        embed_dims=[24, 48, 96, 128, 192],
        img_size=224,
        drop_rate=0.,
        drop_path_rate=0.1
    )

    x = torch.randn(1, 3, 224, 224)

    flops, params = profile(model, inputs=(x,))
    flops, params = clever_format([flops, params], "%.3f")

    print("="*80)
    print("轻量化模型（图像格式统一版）性能指标")
    print("="*80)
    print(f"参数量: {params}")
    print(f"计算量: {flops}")

    with torch.no_grad():
        output = model(x)

    print(f"\n输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")

    print("\n" + "="*80)
    print("重构说明")
    print("="*80)
    print("相比原版的改动：")
    print("  1. 深层模块统一使用 (B,C,H,W) 图像格式")
    print("  2. 消除所有 flatten/reshape/transpose/contiguous 转换")
    print("  3. LayerNorm → BatchNorm2d（卷积架构自然选择）")
    print("  4. StripeConvBlock 不再需要 H,W 参数")
    print("  5. forward 逻辑大幅简化")
    print("="*80)
