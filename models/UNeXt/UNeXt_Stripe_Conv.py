"""
UNeXt-Stripe-Conv: 全卷积+分层移位版本

核心改进：
1. ✅ 将所有MLP替换为3×3卷积操作
2. ✅ 在每个编码器层都加入自适应移位操作
3. ✅ 分层移位策略 - 根据特征图尺度调整移位距离和方向

分层移位设计（针对激光条纹特征）：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
层级          分辨率      移位距离    主要方向      目的
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Encoder1     H×W         1-2px      垂直+对角    条纹边缘检测
Encoder2     H/2×W/2     2-3px      垂直主导     条纹宽度感知
Encoder3     H/4×W/4     3-4px      全方向       条纹形态捕获
Encoder4     H/8×W/8     4-6px      垂直+长距   全局连续性
Encoder5     H/16×W/16   6-8px      全方向       语义理解
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

版本：v2.0 - 全卷积+分层移位
作者：基于UNeXt改进
日期：2025-01
"""

import torch
from torch import nn
import torch.nn.functional as F
import math
from timm.layers import DropPath, to_2tuple, trunc_normal_


# ==================== 分层移位模块 ====================

class ShallowLayerShift(nn.Module):
    """
    浅层编码器移位（Encoder1, Encoder2）
    - 小移位距离（1-2像素）
    - 垂直方向为主 + 对角线
    - 目标：捕获条纹边缘、细节变化
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 6  # 分成6份

        # 垂直方向（40%通道）- 捕获条纹主方向
        x1 = torch.roll(x[:, :c, :, :], shifts=-1, dims=2)      # 上移1
        x2 = torch.roll(x[:, c:2*c, :, :], shifts=1, dims=2)    # 下移1

        # 对角方向（30%通道）- 捕获条纹边缘
        x3 = torch.roll(x[:, 2*c:3*c, :, :], shifts=(-1, -1), dims=(2, 3))  # 左上
        x4 = torch.roll(x[:, 3*c:4*c, :, :], shifts=(-1, 1), dims=(2, 3))   # 右上

        # 水平方向（10%通道）- 辅助
        x5 = torch.roll(x[:, 4*c:5*c, :, :], shifts=-1, dims=3)  # 左移1

        # 保持原始（20%通道）
        x6 = x[:, 5*c:, :, :]

        return torch.cat([x1, x2, x3, x4, x5, x6], dim=1)


class MidLayerShift(nn.Module):
    """
    中层编码器移位（Encoder3）
    - 中等移位距离（2-3像素）
    - 垂直方向权重增加
    - 目标：捕获条纹整体形态
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 7  # 分成7份

        # 垂直方向（50%通道）- 主要方向
        x1 = torch.roll(x[:, :c, :, :], shifts=-2, dims=2)      # 上移2
        x2 = torch.roll(x[:, c:2*c, :, :], shifts=-3, dims=2)   # 上移3（远距离）
        x3 = torch.roll(x[:, 2*c:3*c, :, :], shifts=2, dims=2)  # 下移2

        # 对角方向（20%通道）
        x4 = torch.roll(x[:, 3*c:4*c, :, :], shifts=(-2, -2), dims=(2, 3))  # 左上

        # 水平方向（10%通道）
        x5 = torch.roll(x[:, 4*c:5*c, :, :], shifts=-2, dims=3)  # 左移2

        # 混合方向（10%通道）
        x6 = torch.roll(x[:, 5*c:6*c, :, :], shifts=(2, 2), dims=(2, 3))  # 右下

        # 保持原始（10%通道）
        x7 = x[:, 6*c:, :, :]

        return torch.cat([x1, x2, x3, x4, x5, x6, x7], dim=1)


class DeepLayerShift(nn.Module):
    """
    深层编码器移位（Encoder4, Encoder5 - MLP层）
    - 大移位距离（4-8像素）
    - 全方向覆盖
    - 目标：捕获全局连续性和语义模式
    """
    def __init__(self, channels, shift_distance=4):
        super().__init__()
        self.channels = channels
        self.shift_dist = shift_distance

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // 9  # 分成9份
        d = self.shift_dist

        # 垂直方向（50%通道）- 长距离连续性
        x1 = torch.roll(x[:, :c, :, :], shifts=-d, dims=2)        # 上移
        x2 = torch.roll(x[:, c:2*c, :, :], shifts=-(d+1), dims=2) # 上移（更远）
        x3 = torch.roll(x[:, 2*c:3*c, :, :], shifts=d, dims=2)    # 下移
        x4 = torch.roll(x[:, 3*c:4*c, :, :], shifts=d+1, dims=2)  # 下移（更远）

        # 对角方向（30%通道）
        x5 = torch.roll(x[:, 4*c:5*c, :, :], shifts=(-d, -d), dims=(2, 3))  # 左上
        x6 = torch.roll(x[:, 5*c:6*c, :, :], shifts=(-d, d), dims=(2, 3))   # 右上
        x7 = torch.roll(x[:, 6*c:7*c, :, :], shifts=(d, -d), dims=(2, 3))   # 左下

        # 水平方向（10%通道）
        x8 = torch.roll(x[:, 7*c:8*c, :, :], shifts=-d, dims=3)  # 左移

        # 保持原始（10%通道）
        x9 = x[:, 8*c:, :, :]

        return torch.cat([x1, x2, x3, x4, x5, x6, x7, x8, x9], dim=1)


# ==================== 卷积块替代MLP ====================

class Conv3x3Block(nn.Module):
    """
    3×3卷积块 - 替代Linear层

    结构：Conv3×3 -> BN -> GELU -> Conv3×3
    优势：
    - 保留空间局部性
    - 感受野更大
    - 参数量相近但效果更好（对于图像任务）
    """
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, padding=1, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x


class StripeConvModule(nn.Module):
    """
    条纹感知卷积模块 - 完全替代MLP

    流程：
    1. 第一次移位 -> 3×3卷积扩展通道
    2. 第二次移位 -> 3×3深度卷积
    3. 第三次移位 -> 3×3卷积恢复通道

    对比原MLP：
    - 原：Linear -> DWConv -> Linear
    - 新：Conv3×3 (with shift at each stage)
    """
    def __init__(self, in_channels, hidden_channels=None, out_channels=None,
                 shift_layer_type='deep', drop=0.):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels * 4

        # 根据层类型选择移位模块
        if shift_layer_type == 'shallow':
            self.shift1 = ShallowLayerShift(hidden_channels)
            self.shift2 = ShallowLayerShift(hidden_channels)
            self.shift3 = ShallowLayerShift(hidden_channels)
        elif shift_layer_type == 'mid':
            self.shift1 = MidLayerShift(hidden_channels)
            self.shift2 = MidLayerShift(hidden_channels)
            self.shift3 = MidLayerShift(hidden_channels)
        else:  # deep
            shift_dist = 4 if shift_layer_type == 'deep' else 6
            self.shift1 = DeepLayerShift(hidden_channels, shift_dist)
            self.shift2 = DeepLayerShift(hidden_channels, shift_dist)
            self.shift3 = DeepLayerShift(hidden_channels, shift_dist)

        # 三个3×3卷积阶段
        self.conv1 = Conv3x3Block(in_channels, hidden_channels)
        self.conv2 = Conv3x3Block(hidden_channels, hidden_channels, groups=hidden_channels)  # 深度卷积
        self.conv3 = nn.Conv2d(hidden_channels, out_channels,
                              kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.act = nn.GELU()
        self.drop = nn.Dropout2d(drop)

    def forward(self, x, H, W):
        """
        x: (B, N, C) 或 (B, C, H, W)
        返回: (B, N, C)
        """
        # 处理输入格式
        if x.dim() == 3:
            B, N, C = x.shape
            x = x.transpose(1, 2).view(B, C, H, W)
            need_flatten = True
        else:
            B, C, H, W = x.shape
            need_flatten = False

        # ========== 第一阶段：扩展通道 ==========
        x = self.conv1(x)           # (B, C, H, W) -> (B, hidden_C, H, W)
        x = self.shift1(x)          # 移位
        x = self.act(x)
        x = self.drop(x)

        # ========== 第二阶段：深度卷积 ==========
        x = self.conv2(x)           # 深度可分离卷积
        x = self.shift2(x)          # 移位
        x = self.act(x)
        x = self.drop(x)

        # ========== 第三阶段：恢复通道 ==========
        x = self.conv3(x)           # (B, hidden_C, H, W) -> (B, out_C, H, W)
        x = self.bn3(x)
        x = self.shift3(x)          # 移位
        x = self.drop(x)

        # 恢复输出格式
        if need_flatten:
            x = x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, N, C)

        return x


class StripeConvBlock(nn.Module):
    """
    条纹感知Block - 使用全卷积结构
    """
    def __init__(self, dim, mlp_ratio=4, drop=0., drop_path=0.,
                 shift_layer_type='deep', norm_layer=nn.LayerNorm):
        super().__init__()

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm = norm_layer(dim)
        hidden_dim = int(dim * mlp_ratio)

        # 使用卷积模块替代MLP
        self.conv_module = StripeConvModule(
            in_channels=dim,
            hidden_channels=hidden_dim,
            out_channels=dim,
            shift_layer_type=shift_layer_type,
            drop=drop
        )

    def forward(self, x, H, W):
        """
        x: (B, N, C)
        """
        x = x + self.drop_path(self.conv_module(self.norm(x), H, W))
        return x


class ShiftedConv2d(nn.Module):
    """
    带移位的卷积层 - 用于编码器
    在卷积前进行空间移位
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, shift_type='shallow'):
        super().__init__()

        # 选择移位层
        if shift_type == 'shallow':
            self.shift = ShallowLayerShift(in_channels)
        elif shift_type == 'mid':
            self.shift = MidLayerShift(in_channels)
        else:
            self.shift = DeepLayerShift(in_channels, shift_distance=4)

        self.conv = nn.Conv2d(in_channels, out_channels,
                             kernel_size=kernel_size,
                             stride=stride,
                             padding=padding)

    def forward(self, x):
        x = self.shift(x)
        x = self.conv(x)
        return x


class OverlapPatchEmbed(nn.Module):
    """Image to Patch Embedding with Shift"""
    def __init__(self, img_size=224, patch_size=7, stride=4,
                 in_chans=3, embed_dim=768, shift_type='mid'):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W

        # 使用带移位的卷积
        self.proj = ShiftedConv2d(in_chans, embed_dim,
                                 kernel_size=patch_size,
                                 stride=stride,
                                 padding=(patch_size[0] // 2, patch_size[1] // 2),
                                 shift_type=shift_type)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


# ==================== 主网络 ====================

class UNext_Stripe_Conv(nn.Module):
    """
    UNeXt-Stripe-Conv: 全卷积 + 分层移位版本

    改进点：
    1. ✅ 所有MLP替换为3×3卷积
    2. ✅ 每个编码器层都有自适应移位
    3. ✅ 分层移位策略（浅→中→深）

    网络结构：
    Encoder:
        Stage1: ShiftedConv(浅层移位) -> Conv -> MaxPool  [H/2×W/2, 16]
        Stage2: ShiftedConv(浅层移位) -> Conv -> MaxPool  [H/4×W/4, 32]
        Stage3: ShiftedConv(中层移位) -> Conv -> MaxPool  [H/8×W/8, 128]
        Stage4: PatchEmbed(中层移位) -> ConvBlock(深层移位)  [H/16×W/16, 160]
        Stage5: PatchEmbed(深层移位) -> ConvBlock(超深移位)  [H/32×W/32, 256]
    """
    def __init__(self, num_classes, input_channels=3, deep_supervision=False,
                 img_size=224, embed_dims=[128, 160, 256],
                 mlp_ratios=[4, 4, 4, 4], drop_rate=0., drop_path_rate=0.,
                 norm_layer=nn.LayerNorm, depths=[1, 1, 1],
                 **kwargs):
        super().__init__()

        # ========== Encoder（所有层都带移位）==========
        # Stage 1: 浅层移位 (H -> H/2)
        self.encoder1 = ShiftedConv2d(input_channels, 16,
                                     kernel_size=3, stride=1, padding=1,
                                     shift_type='shallow')
        self.ebn1 = nn.BatchNorm2d(16)

        # Stage 2: 浅层移位 (H/2 -> H/4)
        self.encoder2 = ShiftedConv2d(16, 32,
                                     kernel_size=3, stride=1, padding=1,
                                     shift_type='shallow')
        self.ebn2 = nn.BatchNorm2d(32)

        # Stage 3: 中层移位 (H/4 -> H/8)
        self.encoder3 = ShiftedConv2d(32, 128,
                                     kernel_size=3, stride=1, padding=1,
                                     shift_type='mid')
        self.ebn3 = nn.BatchNorm2d(128)

        # Stage 4-5: 深层卷积块（带深层移位）
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])
        self.dnorm3 = norm_layer(160)
        self.dnorm4 = norm_layer(128)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Stage 4: 使用深层移位的卷积块
        self.block1 = nn.ModuleList([StripeConvBlock(
            dim=embed_dims[1], mlp_ratio=4, drop=drop_rate,
            drop_path=dpr[0], shift_layer_type='deep', norm_layer=norm_layer)])

        # Stage 5: 使用超深层移位的卷积块
        self.block2 = nn.ModuleList([StripeConvBlock(
            dim=embed_dims[2], mlp_ratio=4, drop=drop_rate,
            drop_path=dpr[1], shift_layer_type='deeper', norm_layer=norm_layer)])

        # Decoder块（也使用卷积结构）
        self.dblock1 = nn.ModuleList([StripeConvBlock(
            dim=embed_dims[1], mlp_ratio=4, drop=drop_rate,
            drop_path=dpr[0], shift_layer_type='deep', norm_layer=norm_layer)])

        self.dblock2 = nn.ModuleList([StripeConvBlock(
            dim=embed_dims[0], mlp_ratio=4, drop=drop_rate,
            drop_path=dpr[1], shift_layer_type='mid', norm_layer=norm_layer)])

        # Patch Embedding（带移位）
        self.patch_embed3 = OverlapPatchEmbed(
            img_size=img_size // 4, patch_size=3, stride=2,
            in_chans=embed_dims[0], embed_dim=embed_dims[1],
            shift_type='mid')

        self.patch_embed4 = OverlapPatchEmbed(
            img_size=img_size // 8, patch_size=3, stride=2,
            in_chans=embed_dims[1], embed_dim=embed_dims[2],
            shift_type='deep')

        # ========== Decoder ==========
        self.decoder1 = nn.Conv2d(256, 160, 3, stride=1, padding=1)
        self.decoder2 = nn.Conv2d(160, 128, 3, stride=1, padding=1)
        self.decoder3 = nn.Conv2d(128, 32, 3, stride=1, padding=1)
        self.decoder4 = nn.Conv2d(32, 16, 3, stride=1, padding=1)
        self.decoder5 = nn.Conv2d(16, 16, 3, stride=1, padding=1)

        self.dbn1 = nn.BatchNorm2d(160)
        self.dbn2 = nn.BatchNorm2d(128)
        self.dbn3 = nn.BatchNorm2d(32)
        self.dbn4 = nn.BatchNorm2d(16)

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
        B = x.shape[0]

        # ========== Encoder（每层都有移位）==========
        # Stage 1: 浅层移位
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out  # [B, 16, H/2, W/2]

        # Stage 2: 浅层移位
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out  # [B, 32, H/4, W/4]

        # Stage 3: 中层移位
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out  # [B, 128, H/8, W/8]

        # Stage 4: 深层移位 + 卷积块
        out, H, W = self.patch_embed3(out)  # [B, N, 160]
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out  # [B, 160, H/16, W/16]

        # Bottleneck: 超深层移位 + 卷积块
        out, H, W = self.patch_embed4(out)  # [B, N, 256]
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # [B, 256, H/32, W/32]

        # ========== Decoder ==========
        # Stage 4
        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)),
                                   scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t4)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for i, blk in enumerate(self.dblock1):
            out = blk(out, H, W)

        # Stage 3
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)),
                                   scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t3)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)

        for i, blk in enumerate(self.dblock2):
            out = blk(out, H, W)

        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # Stage 2
        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)),
                                   scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t2)

        # Stage 1
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)),
                                   scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t1)

        out = F.relu(F.interpolate(self.decoder5(out),
                                   scale_factor=(2, 2), mode='bilinear'))

        return self.final(out)


# ==================== 导出 ====================
__all__ = ['UNext_Stripe_Conv', 'StripeConvModule', 'ShiftedConv2d',
           'ShallowLayerShift', 'MidLayerShift', 'DeepLayerShift']


if __name__ == '__main__':
    # 测试代码
    model = UNext_Stripe_Conv(num_classes=1, input_channels=3)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")
