"""
SLE-UNet: Shift-enhanced Lightweight U-Net with Edge Decoder

论文命名统一版，所有模块名称与论文一致：
- DSConv: Depthwise Separable Convolution（深度可分离卷积）
- MDS: Multi-Directional Spatial Shift（多方向空间移位）
- SSCB: Spatial-Shift Convolution Block（空间移位卷积块）
- CAM: Channel Attention Module（通道注意力模块）
- SAM: Spatial Attention Module（空间注意力模块）
- TBED: Triple-Branch Edge Decoder（三支路边缘解码器）
- LPD: Lightweight Patch Downsampling（轻量化补丁下采样）
- LPU: Lightweight Patch Upsampling（轻量化补丁上采样）
- SLEUNet: 主模型
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, trunc_normal_


# ==================== 深度可分离卷积（DSConv） ====================

class DSConv(nn.Module):
    """
    Depthwise Separable Convolution（深度可分离卷积）
    DW + PW + BN
    """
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


# ==================== 多方向空间移位（MDS） ====================

class MDS(nn.Module):
    """
    Multi-Directional Spatial Shift（多方向空间移位）
    仅深层编码器（Stage 4-5）使用，9方向通道移位，零参数。
    """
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


# ==================== 浅层编码器卷积模块 ====================

class ShallowConv(nn.Module):
    """
    浅层编码器/解码器卷积模块
    - 浅层（Stage 1-3）：直接DSConv（无移位）
    - 深层（Stage 4-5）：MDS + DSConv
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, use_shift=False):
        super().__init__()

        if use_shift:
            self.shift = MDS(in_channels, shift_distance=4)
        else:
            self.shift = None

        self.conv = DSConv(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x):
        if self.shift is not None:
            x = self.shift(x)
        x = self.conv(x)
        return x


# ==================== 空间移位卷积块（SSCB） ====================

class SSCB(nn.Module):
    """
    Spatial-Shift Convolution Block（空间移位卷积块）

    深层编码器和解码器（Stage 4-5）的核心构建块。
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
            self.shift = MDS(dim_in, shift_distance=4)
        else:
            self.shift = None

        # 深度可分离卷积（token mixing + 通道变换）
        self.conv1 = DSConv(dim_in, dim_out, kernel_size=3, padding=1)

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

class CAM(nn.Module):
    """Channel Attention Module（通道注意力模块，CBAM风格）"""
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


class SAM(nn.Module):
    """Spatial Attention Module（空间注意力模块，CBAM风格）"""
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


# ==================== 三支路边缘解码器（TBED） ====================

class TBED(nn.Module):
    """
    Triple-Branch Edge Decoder（三支路边缘解码器）

    三条支路：
    1. Branch-E（边缘检测支路）：使用1×7、1×5、1×9固定卷积核
    2. Branch-M（微观信息支路）：使用1×1卷积提取微观特征
    3. Branch-T（传统卷积支路）：使用3×3卷积

    融合方式：CAM + SAM 加权融合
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
        self.channel_attention = CAM(fusion_channels, reduction=16)
        self.spatial_attention = SAM(kernel_size=7)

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
        # Branch-E: 边缘检测支路
        edge_1x7 = self.edge_conv_1x7(x)
        edge_1x5 = self.edge_conv_1x5(x)
        edge_1x9 = self.edge_conv_1x9(x)
        edge_features = torch.cat([edge_1x7, edge_1x5, edge_1x9], dim=1)

        edge_features = self.edge_bn(edge_features)
        edge_features = F.relu(edge_features, inplace=True)

        # Branch-M: 微观信息支路
        micro_features = self.micro_conv(x)

        # Branch-T: 传统卷积支路
        traditional_features = self.traditional_conv(x)

        # 三支路融合：CAM + SAM
        combined = torch.cat([edge_features, micro_features, traditional_features], dim=1)

        ca = self.channel_attention(combined)
        combined = combined * ca

        sa = self.spatial_attention(combined)
        combined = combined * sa

        out = self.fusion(combined)
        return out


# ==================== 轻量化补丁下采样（LPD） ====================

class LPD(nn.Module):
    """
    Lightweight Patch Downsampling（轻量化补丁下采样）

    输入 (B, C, H, W)，输出 (B, C, H/2, W/2)。
    使用 DSConv(stride=2) + BatchNorm2d 实现。
    """
    def __init__(self, patch_size=3, stride=2, in_chans=3):
        super().__init__()

        self.proj = DSConv(
            in_chans, in_chans,
            kernel_size=patch_size, stride=stride,
            padding=patch_size // 2
        )
        self.norm = nn.BatchNorm2d(in_chans)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


# ==================== 轻量化补丁上采样（LPU） ====================

class LPU(nn.Module):
    """
    Lightweight Patch Upsampling（轻量化补丁上采样）

    输入 (B, C, H, W)，输出 (B, C, 2H, 2W)。
    使用 ConvTranspose2d + BatchNorm2d 实现。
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


# ==================== 主模型：SLE-UNet ====================

class SLEUNet(nn.Module):
    """
    SLE-UNet: Shift-enhanced Lightweight U-Net with Edge Decoder
    移位增强轻量化边缘解码U型网络

    五阶段对称编码器-解码器结构：
    - Stage 1-3（浅层）：DSConv + BN + ReLU
    - Stage 4-5（深层）：SSCB（MDS + DSConv + MLP，双残差融合）
    - 解码器末端：TBED（三支路边缘解码器）
    - 跳跃连接：逐元素加法
    """
    def __init__(self, num_classes=1, input_channels=3,
                 embed_dims=[32, 64, 128, 160, 256],
                 img_size=224, drop_rate=0., drop_path_rate=0.1):
        super().__init__()

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 4)]

        # ==================== 编码器 ====================

        # Stage 1：DSConv（无移位）
        self.encoder1 = ShallowConv(
            input_channels, embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn1 = nn.BatchNorm2d(embed_dims[0])

        # Stage 2：DSConv（无移位）
        self.encoder2 = ShallowConv(
            embed_dims[0], embed_dims[1],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn2 = nn.BatchNorm2d(embed_dims[1])

        # Stage 3：DSConv（无移位）
        self.encoder3 = ShallowConv(
            embed_dims[1], embed_dims[2],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.ebn3 = nn.BatchNorm2d(embed_dims[2])

        # Stage 3→4：LPD（轻量化补丁下采样）
        self.patch_embed3 = LPD(
            patch_size=3, stride=2,
            in_chans=embed_dims[2]
        )

        # Stage 4：SSCB（空间移位卷积块）
        self.encoder_block1 = nn.ModuleList([SSCB(
            dim_in=embed_dims[2], dim_out=embed_dims[3],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=True
        )])
        # self.norm4 = nn.BatchNorm2d(embed_dims[3])

        # Stage 4→5：LPD（轻量化补丁下采样）
        self.patch_embed4 = LPD(
            patch_size=3, stride=2,
            in_chans=embed_dims[3]
        )

        # Stage 5：SSCB×2（瓶颈层）
        self.encoder_block2_dim = nn.ModuleList([SSCB(
            dim_in=embed_dims[3], dim_out=embed_dims[4],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=True
        )])

        self.encoder_block2_same = nn.ModuleList([SSCB(
            dim_in=embed_dims[4], dim_out=embed_dims[4],
            mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=True
        )])
        # self.norm5 = nn.BatchNorm2d(embed_dims[4])

        # ==================== 解码器（对称） ====================

        # Stage 5 解码：SSCB×2
        self.decoder_block2_same = nn.ModuleList([SSCB(
            dim_in=embed_dims[4], dim_out=embed_dims[4],
            mlp_ratio=2.0, drop=drop_rate,
            drop_path=dpr[2], use_shift=True
        )])

        self.decoder_block2_dim = nn.ModuleList([SSCB(
            dim_in=embed_dims[4], dim_out=embed_dims[3],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[1], use_shift=True
        )])
        # self.dnorm5 = nn.BatchNorm2d(embed_dims[3])

        # Stage 4 解码：LPU + SSCB
        self.patch_upsample4 = LPU(
            in_chans=embed_dims[3], scale_factor=2
        )

        self.decoder_block1 = nn.ModuleList([SSCB(
            dim_in=embed_dims[3], dim_out=embed_dims[2],
            mlp_ratio=1.5, drop=drop_rate,
            drop_path=dpr[0], use_shift=True
        )])
        # self.dnorm4 = nn.BatchNorm2d(embed_dims[2])

        # Stage 3 解码：LPU + DSConv
        self.patch_upsample3 = LPU(
            in_chans=embed_dims[2], scale_factor=2
        )

        self.decoder3 = ShallowConv(
            embed_dims[2], embed_dims[1],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn3 = nn.BatchNorm2d(embed_dims[1])

        # Stage 2 解码：双线性插值 + DSConv
        self.decoder2 = ShallowConv(
            embed_dims[1], embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn2 = nn.BatchNorm2d(embed_dims[0])

        # Stage 1 解码：双线性插值 + DSConv
        self.decoder1 = ShallowConv(
            embed_dims[0], embed_dims[0],
            kernel_size=3, stride=1, padding=1,
            use_shift=False
        )
        self.dbn1 = nn.BatchNorm2d(embed_dims[0])

        # TBED（三支路边缘解码器）
        self.edge_decoder = TBED(
            in_channels=embed_dims[0], out_channels=16
        )

        # 最终输出层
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

        # Stage 1: DSConv → BN → ReLU → MaxPool
        out = self.encoder1(x)
        out = self.ebn1(out)
        out = F.relu(out, inplace=True)
        t1 = out
        out = F.max_pool2d(out, 2, 2)

        # Stage 2: DSConv → BN → ReLU → MaxPool
        out = self.encoder2(out)
        out = self.ebn2(out)
        out = F.relu(out, inplace=True)
        t2 = out
        out = F.max_pool2d(out, 2, 2)

        # Stage 3: DSConv → BN → ReLU
        out = self.encoder3(out)
        out = self.ebn3(out)
        out = F.relu(out, inplace=True)
        t3 = out

        # Stage 3→4: LPD（轻量化补丁下采样）
        out = self.patch_embed3(out)

        # Stage 4: SSCB → StageNorm
        for blk in self.encoder_block1:
            out = blk(out)
        # out = self.norm4(out)
        t4 = out

        # Stage 4→5: LPD（轻量化补丁下采样）
        out = self.patch_embed4(out)

        # Stage 5: SSCB×2 → StageNorm（瓶颈层）
        for blk in self.encoder_block2_dim:
            out = blk(out)
        for blk in self.encoder_block2_same:
            out = blk(out)
        # out = self.norm5(out)

        # ==================== 解码器 ====================

        # Stage 5 解码: SSCB×2 → StageNorm
        for blk in self.decoder_block2_same:
            out = blk(out)
        for blk in self.decoder_block2_dim:
            out = blk(out)
        # out = self.dnorm5(out)

        # Stage 4 解码: LPU → Skip(+t4) → SSCB → StageNorm
        out = self.patch_upsample4(out)
        out = out + t4
        for blk in self.decoder_block1:
            out = blk(out)
        # out = self.dnorm4(out)

        # Stage 3 解码: LPU → Skip(+t3) → DSConv → BN → ReLU
        out = self.patch_upsample3(out)
        out = out + t3
        out = self.decoder3(out)
        out = self.dbn3(out)
        out = F.relu(out, inplace=True)

        # Stage 2 解码: Bilinear → Skip(+t2) → DSConv → BN → ReLU
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t2
        out = self.decoder2(out)
        out = self.dbn2(out)
        out = F.relu(out, inplace=True)

        # Stage 1 解码: Bilinear → Skip(+t1) → DSConv → BN → ReLU
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = out + t1
        out = self.decoder1(out)
        
        out = self.dbn1(out)
        out = F.relu(out, inplace=True)

        # TBED（三支路边缘解码器）
        out = self.edge_decoder(out)

        # 最终输出: Conv 1×1
        out = self.final(out)

        return out


if __name__ == '__main__':
    from thop import profile, clever_format

    model = SLEUNet(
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
    print("SLE-UNet 性能指标")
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
    print("模块命名对照表（代码 ↔ 论文）")
    print("="*80)
    print("  DSConv       — Depthwise Separable Convolution（深度可分离卷积）")
    print("  MDS          — Multi-Directional Spatial Shift（多方向空间移位）")
    print("  ShallowConv  — 浅层编码器/解码器卷积模块（DSConv wrapper）")
    print("  SSCB         — Spatial-Shift Convolution Block（空间移位卷积块）")
    print("  CAM          — Channel Attention Module（通道注意力模块）")
    print("  SAM          — Spatial Attention Module（空间注意力模块）")
    print("  TBED         — Triple-Branch Edge Decoder（三支路边缘解码器）")
    print("  LPD          — Lightweight Patch Downsampling（轻量化补丁下采样）")
    print("  LPU          — Lightweight Patch Upsampling（轻量化补丁上采样）")
    print("  SLEUNet      — Shift-enhanced Lightweight U-Net with Edge Decoder")
    print("="*80)