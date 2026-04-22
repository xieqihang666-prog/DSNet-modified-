"""
SeaFormer 蒸馏版本
支持返回中间特征用于多分辨率蒸馏训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.Seaformer.Seaformer import SeaFormer_Seg


class SeaFormer_Distillation(nn.Module):
    """
    SeaFormer 蒸馏版本
    在forward时同时返回最终输出和中间特征

    Args:
        type: 模型类型 ('tiny', 'small', 'base', 'large')
        pretrained: 是否使用预训练权重
        return_features: 是否返回中间特征（用于蒸馏）
    """

    def __init__(self, type='tiny', pretrained=False, return_features=True):
        super().__init__()

        self.return_features = return_features

        # 使用原始的SeaFormer_Seg模型
        self.model = SeaFormer_Seg(type=type, pretrained=pretrained)

        # 注册hook来获取中间特征
        self.intermediate_features = {}

        if return_features:
            # 在backbone的输出处添加hook
            self._register_hooks()

    def _register_hooks(self):
        """注册forward hooks来捕获中间特征"""

        def get_activation(name):
            def hook(module, input, output):
                self.intermediate_features[name] = output
            return hook

        # 在backbone的最后添加hook
        # 注意：这里假设backbone返回的是多尺度特征
        # 具体的hook位置可以根据需求调整

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, C, H, W]

        Returns:
            如果return_features=True:
                output: 最终输出 [B, num_classes, H, W]
                features: 中间特征字典
            否则:
                output: 最终输出 [B, num_classes, H, W]
        """

        # 获取backbone特征
        backbone_features = self.model.backbone(x)

        # 通过分割头
        seg_output = self.model.seg_head(backbone_features)

        # 上采样到输入尺寸
        output = F.interpolate(
            seg_output,
            size=x.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        if self.return_features:
            # 返回输出和中间特征
            features = {
                'backbone_features': backbone_features,  # backbone的多尺度特征
                'seg_features': seg_output,  # 分割头的输出（未上采样）
            }
            return output, features
        else:
            return output


class SeaFormerDistillationWrapper(nn.Module):
    """
    简化版的SeaFormer包装器，用于蒸馏训练
    直接使用原始模型，在训练时手动提取特征
    """

    def __init__(self, num_classes=1, model_type='tiny', pretrained=False):
        super().__init__()

        self.num_classes = num_classes
        self.model_type = model_type

        # 创建SeaFormer模型
        self.model = SeaFormer_Seg(type=model_type, pretrained=pretrained)

    def forward(self, x, return_features=False):
        """
        前向传播

        Args:
            x: 输入图像 [B, C, H, W]
            return_features: 是否返回中间特征

        Returns:
            如果return_features=True:
                (output, backbone_features, seg_features)
            否则:
                output
        """

        # 获取backbone特征
        backbone_features = self.model.backbone(x)

        # 通过分割头
        seg_features = self.model.seg_head(backbone_features)

        # 上采样到输入尺寸
        output = F.interpolate(
            seg_features,
            size=x.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        if return_features:
            return output, backbone_features, seg_features
        else:
            return output


def create_seaformer_for_distillation(num_classes=1, model_type='tiny', pretrained=False):
    """
    创建用于蒸馏的SeaFormer模型

    Args:
        num_classes: 类别数
        model_type: 模型类型 ('tiny', 'small', 'base', 'large')
        pretrained: 是否使用预训练权重

    Returns:
        model: SeaFormer模型包装器
    """
    return SeaFormerDistillationWrapper(
        num_classes=num_classes,
        model_type=model_type,
        pretrained=pretrained
    )


if __name__ == "__main__":
    # 测试
    model = SeaFormerDistillationWrapper(num_classes=1, model_type='tiny')
    x = torch.randn(2, 3, 224, 224)

    # 不返回特征
    output = model(x, return_features=False)
    print(f"Output shape: {output.shape}")

    # 返回特征
    output, backbone_feats, seg_feats = model(x, return_features=True)
    print(f"Output shape: {output.shape}")
    print(f"Backbone features: {len(backbone_feats)} scales")
    for i, feat in enumerate(backbone_feats):
        print(f"  Scale {i}: {feat.shape}")
    print(f"Seg features shape: {seg_feats.shape}")
