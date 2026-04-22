"""
消融实验汇总验证脚本

运行方式：
    python run_all_ablations.py

功能：
  - 实例化所有消融模型 + 基线模型
  - 验证输出 shape 正确
  - 打印各模型参数量对比表
  - （可选）使用 thop 计算 FLOPs
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

# 导入基线模型
from Custom_Symmetric_UNet_Lightweight_ImageFmt import CustomSymmetricUNetLightweight as Baseline

# 导入所有消融模型
from ablation_exp.Ablation_A_NoShift import AblationA_NoShift
from ablation_exp.Ablation_B_SimpleEdgeDecoder import AblationB_SimpleEdgeDecoder
from ablation_exp.Ablation_C_EdgeDecoderNoAttention import AblationC_EdgeDecoderNoAttention
from ablation_exp.Ablation_D_SingleBranchEdge import AblationD_SingleBranchEdge
from ablation_exp.Ablation_E_NoSkipConnection import AblationE_NoSkipConnection
from ablation_exp.Ablation_F_StdConv import AblationF_StdConv
from ablation_exp.Ablation_G_NoMLP import AblationG_NoMLP

EMBED_DIMS = [24, 48, 96, 128, 192]
COMMON_KWARGS = dict(num_classes=1, input_channels=3, embed_dims=EMBED_DIMS, img_size=224)

MODELS = {
    "Baseline (Full Model)":         Baseline(**COMMON_KWARGS),
    "Ablation A - No Shift":         AblationA_NoShift(**COMMON_KWARGS),
    "Ablation B - Simple EdgeDec":   AblationB_SimpleEdgeDecoder(**COMMON_KWARGS),
    "Ablation C - EdgeDec No Attn":  AblationC_EdgeDecoderNoAttention(**COMMON_KWARGS),
    "Ablation D - Single Branch":    AblationD_SingleBranchEdge(**COMMON_KWARGS),
    "Ablation E - No Skip Conn":     AblationE_NoSkipConnection(**COMMON_KWARGS),
    "Ablation F - Std Conv":         AblationF_StdConv(**COMMON_KWARGS),
    "Ablation G - No MLP":           AblationG_NoMLP(**COMMON_KWARGS),
}

x = torch.randn(1, 3, 224, 224)

print("=" * 75)
print(f"{'模型名称':<35} {'参数量':>12} {'输出Shape':>15} {'状态':>8}")
print("=" * 75)

baseline_params = None
for name, model in MODELS.items():
    model.eval()
    try:
        with torch.no_grad():
            out = model(x)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if baseline_params is None:
            baseline_params = trainable
        delta = trainable - baseline_params
        delta_str = f"({'+' if delta >= 0 else ''}{delta:,})" if delta != 0 else "(基线)"
        print(f"{name:<35} {trainable:>12,} {str(out.shape):>15}  {delta_str}")
    except Exception as e:
        print(f"{name:<35} {'ERROR':>12} {'':>15}  {str(e)[:30]}")

print("=" * 75)

# 尝试用 thop 计算 FLOPs（如果已安装）
try:
    from thop import profile, clever_format
    print("\n" + "=" * 75)
    print(f"{'模型名称':<35} {'参数量':>10} {'FLOPs':>12}")
    print("=" * 75)
    for name, model in MODELS.items():
        model.eval()
        try:
            with torch.no_grad():
                flops, params = profile(model, inputs=(x,), verbose=False)
            flops_str, params_str = clever_format([flops, params], "%.3f")
            print(f"{name:<35} {params_str:>10} {flops_str:>12}")
        except Exception as e:
            print(f"{name:<35} {'ERROR':>10} {str(e)[:20]:>12}")
    print("=" * 75)
except ImportError:
    print("\n提示：安装 thop 可计算 FLOPs: pip install thop")
