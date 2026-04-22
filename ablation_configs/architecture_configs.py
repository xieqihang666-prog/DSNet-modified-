"""
架构组件消融实验配置
Stage 5-7: StripeConvBlock, OverlapPatchEmbed, 全卷积架构

包含三个阶段的消融实验：
- 阶段5: StripeConvBlock 消融
- 阶段6: OverlapPatchEmbed 消融
- 阶段7: 全卷积架构 消融
"""


# ==================== 阶段5: StripeConvBlock 消融 ====================

class StripeConvBlockConfig:
    """StripeConvBlock配置基类"""

    def __init__(self):
        self.exp_name = "exp_5_1_baseline"
        self.description = "完整StripeConvBlock"

        # StripeConvBlock 配置
        self.use_stripe_conv_block = True  # 是否使用StripeConvBlock
        self.mlp_ratio = 4.0  # MLP扩展比例
        self.use_residual = True  # 是否使用残差连接
        self.drop_path_rate = 0.0  # DropPath率

    def to_dict(self):
        return {
            'exp_name': self.exp_name,
            'description': self.description,
            'use_stripe_conv_block': self.use_stripe_conv_block,
            'mlp_ratio': self.mlp_ratio,
            'use_residual': self.use_residual,
            'drop_path_rate': self.drop_path_rate,
        }

    def __repr__(self):
        return f"{self.exp_name}: {self.description}"


class Exp_5_1_Baseline(StripeConvBlockConfig):
    """Exp-5.1: 完整StripeConvBlock (Baseline)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_1_baseline"
        self.description = "完整StripeConvBlock - Baseline"
        self.use_stripe_conv_block = True
        self.mlp_ratio = 4.0
        self.use_residual = True
        self.drop_path_rate = 0.0


class Exp_5_2_NoStripeBlock(StripeConvBlockConfig):
    """Exp-5.2: 移除StripeConvBlock，改用标准卷积"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_2_no_stripe_block"
        self.description = "移除StripeConvBlock，使用标准Conv"
        self.use_stripe_conv_block = False


class Exp_5_3_MLPRatio2(StripeConvBlockConfig):
    """Exp-5.3: MLP ratio=2"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_3_mlp_ratio_2"
        self.description = "MLP扩展比例=2 (减小模型容量)"
        self.use_stripe_conv_block = True
        self.mlp_ratio = 2.0


class Exp_5_4_MLPRatio8(StripeConvBlockConfig):
    """Exp-5.4: MLP ratio=8"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_4_mlp_ratio_8"
        self.description = "MLP扩展比例=8 (增大模型容量)"
        self.use_stripe_conv_block = True
        self.mlp_ratio = 8.0


class Exp_5_5_NoResidual(StripeConvBlockConfig):
    """Exp-5.5: 移除残差连接"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_5_no_residual"
        self.description = "移除残差连接"
        self.use_stripe_conv_block = True
        self.use_residual = False


class Exp_5_6_NoDropPath(StripeConvBlockConfig):
    """Exp-5.6: 移除DropPath"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_5_6_no_drop_path"
        self.description = "移除DropPath正则化"
        self.use_stripe_conv_block = True
        self.drop_path_rate = 0.0  # 默认就是0，这里显式设置


# ==================== 阶段6: OverlapPatchEmbed 消融 ====================

class PatchEmbedConfig:
    """OverlapPatchEmbed配置基类"""

    def __init__(self):
        self.exp_name = "exp_6_1_baseline"
        self.description = "完整OverlapPatchEmbed"

        # PatchEmbed 配置
        self.use_overlap_patch_embed = True  # 是否使用重叠Patch Embed
        self.patch_size_3 = 3  # patch_embed3的patch大小
        self.stride_3 = 2  # patch_embed3的stride
        self.patch_size_4 = 3  # patch_embed4的patch大小
        self.stride_4 = 2  # patch_embed4的stride
        self.use_layer_norm = True  # 是否使用LayerNorm

    def to_dict(self):
        return {
            'exp_name': self.exp_name,
            'description': self.description,
            'use_overlap_patch_embed': self.use_overlap_patch_embed,
            'patch_size_3': self.patch_size_3,
            'stride_3': self.stride_3,
            'patch_size_4': self.patch_size_4,
            'stride_4': self.stride_4,
            'use_layer_norm': self.use_layer_norm,
        }

    def __repr__(self):
        return f"{self.exp_name}: {self.description}"


class Exp_6_1_Baseline(PatchEmbedConfig):
    """Exp-6.1: 完整OverlapPatchEmbed (Baseline)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_6_1_baseline"
        self.description = "完整OverlapPatchEmbed - Baseline"


class Exp_6_2_NoOverlap(PatchEmbedConfig):
    """Exp-6.2: 改用标准Patch Embed (无重叠)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_6_2_no_overlap"
        self.description = "标准Patch Embed (patch=stride，无重叠)"
        self.use_overlap_patch_embed = False


class Exp_6_3_PatchSize5(PatchEmbedConfig):
    """Exp-6.3: patch_size=5, stride=2"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_6_3_patch_size_5"
        self.description = "Patch大小=5, stride=2"
        self.patch_size_3 = 5
        self.patch_size_4 = 5


class Exp_6_4_PatchSize7(PatchEmbedConfig):
    """Exp-6.4: patch_size=7, stride=4"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_6_4_patch_size_7"
        self.description = "Patch大小=7, stride=4"
        self.patch_size_3 = 7
        self.stride_3 = 4
        self.patch_size_4 = 7
        self.stride_4 = 4


class Exp_6_5_NoLayerNorm(PatchEmbedConfig):
    """Exp-6.5: 移除LayerNorm"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_6_5_no_layer_norm"
        self.description = "移除LayerNorm归一化"
        self.use_layer_norm = False


# ==================== 阶段7: 全卷积架构消融 ====================

class ArchitectureConfig:
    """全卷积架构配置基类"""

    def __init__(self):
        self.exp_name = "exp_7_1_baseline"
        self.description = "移位卷积+StripeConvBlock (当前架构)"

        # 编码器配置
        self.encoder_type = 'shift_conv'  # 'shift_conv', 'standard_conv', 'pure_conv_3x3'
        self.use_encoder_shift = True  # 是否在编码器使用移位
        self.use_encoder_stripe_block = True  # 是否在编码器使用StripeConvBlock

        # 解码器配置
        self.decoder_type = 'standard_conv'  # 'standard_conv', 'pure_conv_3x3'
        self.use_decoder_stripe_block = False  # 是否在解码器使用StripeConvBlock

    def to_dict(self):
        return {
            'exp_name': self.exp_name,
            'description': self.description,
            'encoder_type': self.encoder_type,
            'use_encoder_shift': self.use_encoder_shift,
            'use_encoder_stripe_block': self.use_encoder_stripe_block,
            'decoder_type': self.decoder_type,
            'use_decoder_stripe_block': self.use_decoder_stripe_block,
        }

    def __repr__(self):
        return f"{self.exp_name}: {self.description}"


class Exp_7_1_Baseline(ArchitectureConfig):
    """Exp-7.1: 移位卷积+StripeConvBlock (当前架构)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_7_1_baseline"
        self.description = "移位卷积+StripeConvBlock - Baseline"
        self.encoder_type = 'shift_conv'
        self.use_encoder_shift = True
        self.use_encoder_stripe_block = True
        self.decoder_type = 'standard_conv'


class Exp_7_2_PureConv3x3(ArchitectureConfig):
    """Exp-7.2: 编码器和解码器都使用纯3×3卷积"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_7_2_pure_conv_3x3"
        self.description = "编码器+解码器全部3×3卷积"
        self.encoder_type = 'pure_conv_3x3'
        self.use_encoder_shift = False
        self.use_encoder_stripe_block = False
        self.decoder_type = 'pure_conv_3x3'


class Exp_7_3_EncoderPureConv(ArchitectureConfig):
    """Exp-7.3: 编码器3×3卷积，解码器保持标准"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_7_3_encoder_pure_conv"
        self.description = "编码器3×3卷积，解码器标准卷积"
        self.encoder_type = 'pure_conv_3x3'
        self.use_encoder_shift = False
        self.use_encoder_stripe_block = False
        self.decoder_type = 'standard_conv'


class Exp_7_4_DecoderPureConv(ArchitectureConfig):
    """Exp-7.4: 编码器保持复杂，解码器3×3卷积"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_7_4_decoder_pure_conv"
        self.description = "编码器移位+StripeBlock，解码器3×3卷积"
        self.encoder_type = 'shift_conv'
        self.use_encoder_shift = True
        self.use_encoder_stripe_block = True
        self.decoder_type = 'pure_conv_3x3'


class Exp_7_5_StandardConv(ArchitectureConfig):
    """Exp-7.5: 标准卷积架构(无移位)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_7_5_standard_conv"
        self.description = "标准卷积架构(无移位无StripeBlock)"
        self.encoder_type = 'standard_conv'
        self.use_encoder_shift = False
        self.use_encoder_stripe_block = False
        self.decoder_type = 'standard_conv'


# ==================== 实验管理器 ====================

class Stage5Manager:
    """阶段5实验管理器: StripeConvBlock消融"""

    def __init__(self):
        self.experiments = {
            'exp_5_1': Exp_5_1_Baseline(),
            'exp_5_2': Exp_5_2_NoStripeBlock(),
            'exp_5_3': Exp_5_3_MLPRatio2(),
            'exp_5_4': Exp_5_4_MLPRatio8(),
            'exp_5_5': Exp_5_5_NoResidual(),
            'exp_5_6': Exp_5_6_NoDropPath(),
        }

    def get_config(self, exp_id):
        if exp_id not in self.experiments:
            raise ValueError(f"实验 {exp_id} 不存在")
        return self.experiments[exp_id]

    def get_all_configs(self):
        return self.experiments


class Stage6Manager:
    """阶段6实验管理器: OverlapPatchEmbed消融"""

    def __init__(self):
        self.experiments = {
            'exp_6_1': Exp_6_1_Baseline(),
            'exp_6_2': Exp_6_2_NoOverlap(),
            'exp_6_3': Exp_6_3_PatchSize5(),
            'exp_6_4': Exp_6_4_PatchSize7(),
            'exp_6_5': Exp_6_5_NoLayerNorm(),
        }

    def get_config(self, exp_id):
        if exp_id not in self.experiments:
            raise ValueError(f"实验 {exp_id} 不存在")
        return self.experiments[exp_id]

    def get_all_configs(self):
        return self.experiments


class Stage7Manager:
    """阶段7实验管理器: 全卷积架构消融"""

    def __init__(self):
        self.experiments = {
            'exp_7_1': Exp_7_1_Baseline(),
            'exp_7_2': Exp_7_2_PureConv3x3(),
            'exp_7_3': Exp_7_3_EncoderPureConv(),
            'exp_7_4': Exp_7_4_DecoderPureConv(),
            'exp_7_5': Exp_7_5_StandardConv(),
        }

    def get_config(self, exp_id):
        if exp_id not in self.experiments:
            raise ValueError(f"实验 {exp_id} 不存在")
        return self.experiments[exp_id]

    def get_all_configs(self):
        return self.experiments


# ==================== 统一管理器 ====================

class ArchitectureAblationManager:
    """架构消融实验统一管理器"""

    def __init__(self):
        self.stage5 = Stage5Manager()
        self.stage6 = Stage6Manager()
        self.stage7 = Stage7Manager()

    def get_config(self, exp_id):
        """根据exp_id自动判断阶段并返回配置"""
        if exp_id.startswith('exp_5'):
            return self.stage5.get_config(exp_id)
        elif exp_id.startswith('exp_6'):
            return self.stage6.get_config(exp_id)
        elif exp_id.startswith('exp_7'):
            return self.stage7.get_config(exp_id)
        else:
            raise ValueError(f"未知的实验ID: {exp_id}")

    def get_all_configs(self):
        """获取所有实验配置"""
        all_exps = {}
        all_exps.update(self.stage5.get_all_configs())
        all_exps.update(self.stage6.get_all_configs())
        all_exps.update(self.stage7.get_all_configs())
        return all_exps

    def print_experiment_summary(self):
        """打印所有实验摘要"""
        print("=" * 80)
        print("架构组件消融实验汇总")
        print("=" * 80)

        print("\n【阶段5: StripeConvBlock 消融】")
        print("-" * 80)
        for exp_id, config in self.stage5.get_all_configs().items():
            print(f"{exp_id}: {config.description}")

        print("\n【阶段6: OverlapPatchEmbed 消融】")
        print("-" * 80)
        for exp_id, config in self.stage6.get_all_configs().items():
            print(f"{exp_id}: {config.description}")

        print("\n【阶段7: 全卷积架构 消融】")
        print("-" * 80)
        for exp_id, config in self.stage7.get_all_configs().items():
            print(f"{exp_id}: {config.description}")

        print("\n" + "=" * 80)


# ==================== 快捷访问函数 ====================

def get_architecture_config(exp_name):
    """获取架构消融实验配置"""
    manager = ArchitectureAblationManager()
    return manager.get_config(exp_name)


def get_all_architecture_experiments():
    """获取所有架构消融实验"""
    manager = ArchitectureAblationManager()
    return manager.get_all_configs()


# ==================== 测试代码 ====================

if __name__ == '__main__':
    manager = ArchitectureAblationManager()
    manager.print_experiment_summary()

    print("\n测试获取单个配置:")
    config = get_architecture_config('exp_5_2')
    print(f"\n{config}")
    print(f"配置: {config.to_dict()}")
