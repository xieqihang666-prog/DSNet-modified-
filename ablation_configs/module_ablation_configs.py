"""
模块级别消融实验配置

核心问题：
1. StripeConvBlock整体是否有用？
2. OverlapPatchEmbed整体是否有用？
3. 两个模块如何组合？

实验设计（2×2矩阵）：
┌─────────────────────────────────────────────────┐
│              │ 有OverlapPatch │ 无OverlapPatch  │
├─────────────────────────────────────────────────┤
│ 有StripeBlock│  Exp-1         │  Exp-2          │
│              │  (Baseline)    │                 │
├─────────────────────────────────────────────────┤
│无StripeBlock │  Exp-3         │  Exp-4          │
│              │                │  (标准UNet)     │
└─────────────────────────────────────────────────┘
"""


class ModuleAblationConfig:
    """模块消融配置基类"""

    def __init__(self):
        self.exp_name = "module_exp_1"
        self.description = "完整模型 - Baseline"

        # 核心模块开关
        self.use_stripe_conv_block = True      # 是否使用StripeConvBlock
        self.use_overlap_patch_embed = True    # 是否使用OverlapPatchEmbed

    def to_dict(self):
        return {
            'exp_name': self.exp_name,
            'description': self.description,
            'use_stripe_conv_block': self.use_stripe_conv_block,
            'use_overlap_patch_embed': self.use_overlap_patch_embed,
        }

    def __repr__(self):
        return f"{self.exp_name}: {self.description}"


# ==================== 4个核心实验 ====================

class ModuleExp1_Baseline(ModuleAblationConfig):
    """
    Exp-1: 完整模型 (Baseline)
    - ✅ StripeConvBlock
    - ✅ OverlapPatchEmbed
    """
    def __init__(self):
        super().__init__()
        self.exp_name = "module_exp_1_baseline"
        self.description = "完整模型: StripeBlock + OverlapPatch"
        self.use_stripe_conv_block = True
        self.use_overlap_patch_embed = True


class ModuleExp2_NoOverlap(ModuleAblationConfig):
    """
    Exp-2: 有StripeConvBlock，无OverlapPatchEmbed
    - ✅ StripeConvBlock
    - ❌ OverlapPatchEmbed → 标准下采样(MaxPool)
    """
    def __init__(self):
        super().__init__()
        self.exp_name = "module_exp_2_no_overlap"
        self.description = "只有StripeBlock，无OverlapPatch"
        self.use_stripe_conv_block = True
        self.use_overlap_patch_embed = False


class ModuleExp3_NoStripeBlock(ModuleAblationConfig):
    """
    Exp-3: 无StripeConvBlock，有OverlapPatchEmbed
    - ❌ StripeConvBlock → 标准Conv+BN+ReLU
    - ✅ OverlapPatchEmbed
    """
    def __init__(self):
        super().__init__()
        self.exp_name = "module_exp_3_no_stripeblock"
        self.description = "只有OverlapPatch，无StripeBlock"
        self.use_stripe_conv_block = False
        self.use_overlap_patch_embed = True


class ModuleExp4_StandardUNet(ModuleAblationConfig):
    """
    Exp-4: 标准UNet架构
    - ❌ StripeConvBlock → 标准卷积
    - ❌ OverlapPatchEmbed → 标准下采样

    这是最简单的UNet架构，作为对照组
    """
    def __init__(self):
        super().__init__()
        self.exp_name = "module_exp_4_standard_unet"
        self.description = "标准UNet: 无StripeBlock + 无OverlapPatch"
        self.use_stripe_conv_block = False
        self.use_overlap_patch_embed = False


# ==================== 实验管理器 ====================

class ModuleAblationManager:
    """模块消融实验管理器"""

    def __init__(self):
        self.experiments = {
            'module_exp_1': ModuleExp1_Baseline(),
            'module_exp_2': ModuleExp2_NoOverlap(),
            'module_exp_3': ModuleExp3_NoStripeBlock(),
            'module_exp_4': ModuleExp4_StandardUNet(),
        }

    def get_config(self, exp_id):
        if exp_id not in self.experiments:
            raise ValueError(f"实验 {exp_id} 不存在. 可用实验: {list(self.experiments.keys())}")
        return self.experiments[exp_id]

    def get_all_configs(self):
        return self.experiments

    def print_experiment_summary(self):
        """打印实验摘要"""
        print("=" * 80)
        print("模块级别消融实验 - 2×2矩阵")
        print("=" * 80)
        print()
        print("消融矩阵:")
        print("┌────────────────┬──────────────────────┬──────────────────────┐")
        print("│                │  ✅ OverlapPatch     │  ❌ OverlapPatch     │")
        print("├────────────────┼──────────────────────┼──────────────────────┤")
        print("│ ✅ StripeBlock │  Exp-1 (Baseline)   │  Exp-2               │")
        print("│                │  完整模型            │  只有StripeBlock     │")
        print("├────────────────┼──────────────────────┼──────────────────────┤")
        print("│ ❌ StripeBlock │  Exp-3               │  Exp-4               │")
        print("│                │  只有OverlapPatch    │  标准UNet            │")
        print("└────────────────┴──────────────────────┴──────────────────────┘")
        print()

        for exp_id, config in self.experiments.items():
            print(f"\n{exp_id.upper()}:")
            print(f"  名称: {config.exp_name}")
            print(f"  描述: {config.description}")
            print(f"  StripeConvBlock: {'✅' if config.use_stripe_conv_block else '❌'}")
            print(f"  OverlapPatchEmbed: {'✅' if config.use_overlap_patch_embed else '❌'}")

        print("\n" + "=" * 80)


# ==================== 快捷访问函数 ====================

def get_module_config(exp_name):
    """获取模块消融实验配置"""
    manager = ModuleAblationManager()
    return manager.get_config(exp_name)


def get_all_module_experiments():
    """获取所有模块消融实验"""
    manager = ModuleAblationManager()
    return manager.get_all_configs()


# ==================== 测试代码 ====================

if __name__ == '__main__':
    manager = ModuleAblationManager()
    manager.print_experiment_summary()

    print("\n测试获取配置:")
    config = get_module_config('module_exp_1')
    print(f"\n{config}")
    print(f"配置: {config.to_dict()}")
