"""
分层移位策略消融实验配置
Stage 4: Hierarchical Shift Strategy Ablation

实验设计：
- Exp-4.1: 完整分层移位 (Baseline)
- Exp-4.2: 移除所有移位操作
- Exp-4.3: 所有层使用ShallowLayerShift
- Exp-4.4: 所有层使用MidLayerShift
- Exp-4.5: 所有层使用DeepLayerShift
- Exp-4.6: 仅Encoder使用移位,Decoder不使用
"""


class ShiftStrategyConfig:
    """移位策略配置基类"""

    def __init__(self):
        # 实验标识
        self.exp_name = "exp_4_1_baseline"
        self.description = "完整分层移位策略"

        # Encoder 移位配置
        self.encoder1_shift = 'shallow'  # 可选: 'shallow', 'mid', 'deep', 'deeper', None
        self.encoder2_shift = 'shallow'
        self.encoder3_shift = 'mid'
        self.patch_embed3_shift = 'mid'
        self.patch_embed4_shift = 'deep'

        # Decoder 移位配置（如果需要的话）
        # 当前模型decoder不使用移位，但预留接口
        self.use_decoder_shift = False

    def to_dict(self):
        """转换为字典格式"""
        return {
            'exp_name': self.exp_name,
            'description': self.description,
            'encoder1_shift': self.encoder1_shift,
            'encoder2_shift': self.encoder2_shift,
            'encoder3_shift': self.encoder3_shift,
            'patch_embed3_shift': self.patch_embed3_shift,
            'patch_embed4_shift': self.patch_embed4_shift,
            'use_decoder_shift': self.use_decoder_shift,
        }

    def __repr__(self):
        return f"{self.exp_name}: {self.description}"


# ==================== 实验配置定义 ====================

class Exp_4_1_Baseline(ShiftStrategyConfig):
    """Exp-4.1: 完整分层移位 (Baseline)"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_1_baseline"
        self.description = "完整分层移位策略 - Baseline"

        # 原始设计：浅层用shallow, 中层用mid, 深层用deep
        self.encoder1_shift = 'shallow'
        self.encoder2_shift = 'shallow'
        self.encoder3_shift = 'mid'
        self.patch_embed3_shift = 'mid'
        self.patch_embed4_shift = 'deep'


class Exp_4_2_NoShift(ShiftStrategyConfig):
    """Exp-4.2: 移除所有移位操作"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_2_no_shift"
        self.description = "移除所有移位操作"

        # 所有位置都不使用移位
        self.encoder1_shift = None
        self.encoder2_shift = None
        self.encoder3_shift = None
        self.patch_embed3_shift = None
        self.patch_embed4_shift = None


class Exp_4_3_UniformShallow(ShiftStrategyConfig):
    """Exp-4.3: 所有层使用ShallowLayerShift"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_3_uniform_shallow"
        self.description = "统一使用浅层移位策略"

        # 所有位置都使用shallow移位
        self.encoder1_shift = 'shallow'
        self.encoder2_shift = 'shallow'
        self.encoder3_shift = 'shallow'
        self.patch_embed3_shift = 'shallow'
        self.patch_embed4_shift = 'shallow'


class Exp_4_4_UniformMid(ShiftStrategyConfig):
    """Exp-4.4: 所有层使用MidLayerShift"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_4_uniform_mid"
        self.description = "统一使用中层移位策略"

        # 所有位置都使用mid移位
        self.encoder1_shift = 'mid'
        self.encoder2_shift = 'mid'
        self.encoder3_shift = 'mid'
        self.patch_embed3_shift = 'mid'
        self.patch_embed4_shift = 'mid'


class Exp_4_5_UniformDeep(ShiftStrategyConfig):
    """Exp-4.5: 所有层使用DeepLayerShift"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_5_uniform_deep"
        self.description = "统一使用深层移位策略"

        # 所有位置都使用deep移位
        self.encoder1_shift = 'deep'
        self.encoder2_shift = 'deep'
        self.encoder3_shift = 'deep'
        self.patch_embed3_shift = 'deep'
        self.patch_embed4_shift = 'deep'


class Exp_4_6_EncoderOnly(ShiftStrategyConfig):
    """Exp-4.6: 仅Encoder使用移位,Decoder不使用"""
    def __init__(self):
        super().__init__()
        self.exp_name = "exp_4_6_encoder_only"
        self.description = "仅Encoder使用移位，Decoder保持标准卷积"

        # Encoder使用原始的分层移位策略
        self.encoder1_shift = 'shallow'
        self.encoder2_shift = 'shallow'
        self.encoder3_shift = 'mid'
        self.patch_embed3_shift = 'mid'
        self.patch_embed4_shift = 'deep'

        # Decoder不使用移位（当前模型设计已经是这样，这个实验用于验证）
        self.use_decoder_shift = False


# ==================== 实验配置管理器 ====================

class AblationExperimentManager:
    """消融实验管理器"""

    def __init__(self):
        self.experiments = {
            'exp_4_1': Exp_4_1_Baseline(),
            'exp_4_2': Exp_4_2_NoShift(),
            'exp_4_3': Exp_4_3_UniformShallow(),
            'exp_4_4': Exp_4_4_UniformMid(),
            'exp_4_5': Exp_4_5_UniformDeep(),
            'exp_4_6': Exp_4_6_EncoderOnly(),
        }

    def get_config(self, exp_id):
        """获取指定实验的配置"""
        if exp_id not in self.experiments:
            raise ValueError(f"实验 {exp_id} 不存在. 可用实验: {list(self.experiments.keys())}")
        return self.experiments[exp_id]

    def get_all_configs(self):
        """获取所有实验配置"""
        return self.experiments

    def print_experiment_summary(self):
        """打印所有实验的摘要信息"""
        print("=" * 80)
        print("阶段4: 分层移位策略消融实验")
        print("=" * 80)

        for exp_id, config in self.experiments.items():
            print(f"\n{exp_id.upper()}:")
            print(f"  名称: {config.exp_name}")
            print(f"  描述: {config.description}")
            print(f"  Encoder1移位: {config.encoder1_shift}")
            print(f"  Encoder2移位: {config.encoder2_shift}")
            print(f"  Encoder3移位: {config.encoder3_shift}")
            print(f"  PatchEmbed3移位: {config.patch_embed3_shift}")
            print(f"  PatchEmbed4移位: {config.patch_embed4_shift}")

        print("\n" + "=" * 80)


# ==================== 快捷访问函数 ====================

def get_ablation_config(exp_name):
    """
    获取指定实验的配置

    Args:
        exp_name: 实验名称，如 'exp_4_1', 'exp_4_2' 等

    Returns:
        ShiftStrategyConfig: 实验配置对象
    """
    manager = AblationExperimentManager()
    return manager.get_config(exp_name)


def get_all_experiments():
    """
    获取所有实验配置

    Returns:
        dict: 所有实验配置的字典
    """
    manager = AblationExperimentManager()
    return manager.get_all_configs()


# ==================== 测试代码 ====================

if __name__ == '__main__':
    # 创建管理器
    manager = AblationExperimentManager()

    # 打印实验摘要
    manager.print_experiment_summary()

    # 测试获取配置
    print("\n测试获取单个配置:")
    config = get_ablation_config('exp_4_2')
    print(f"\n{config}")
    print(f"配置字典: {config.to_dict()}")
