import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def draw_network_architecture():
    """绘制CustomSymmetricUNet网络架构图"""

    fig, ax = plt.subplots(1, 1, figsize=(20, 28))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 30)
    ax.axis('off')

    # 定义颜色方案
    color_input = '#E8F5E9'
    color_encoder = '#BBDEFB'
    color_pool = '#FFE0B2'
    color_stripe = '#F8BBD0'
    color_decoder = '#C5E1A5'
    color_skip = '#FFD54F'
    color_output = '#FFCCBC'

    # 绘制函数
    def draw_box(x, y, width, height, text, shape_text, color, fontsize=10):
        box = FancyBboxPatch((x, y), width, height,
                            boxstyle="round,pad=0.1",
                            edgecolor='black',
                            facecolor=color,
                            linewidth=2)
        ax.add_patch(box)
        ax.text(x + width/2, y + height/2 + 0.15, text,
               ha='center', va='center', fontsize=fontsize, weight='bold')
        ax.text(x + width/2, y + height/2 - 0.15, shape_text,
               ha='center', va='center', fontsize=fontsize-1, style='italic')

    def draw_arrow(x1, y1, x2, y2, style='->', color='black', linewidth=2):
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                               arrowstyle=style,
                               color=color,
                               linewidth=linewidth,
                               mutation_scale=20)
        ax.add_patch(arrow)

    def draw_skip_connection(x1, y1, x2, y2, label):
        # 绘制跳跃连接（弧线）
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', lw=2, color='red',
                                 connectionstyle="arc3,rad=.5"))
        # 标注
        mid_x = (x1 + x2) / 2 + 2
        mid_y = (y1 + y2) / 2
        ax.text(mid_x, mid_y, label, ha='center', va='center',
               fontsize=9, color='red', weight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red'))

    # ==================== 绘制网络结构 ====================

    y_pos = 28
    x_encoder = 3
    x_decoder = 13

    # 输入层
    draw_box(x_encoder, y_pos, 3, 0.8, 'Input', '[B, 3, 224, 224]', color_input, 11)
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # ==================== 编码器 ====================

    # 第1层编码器
    draw_box(x_encoder, y_pos, 3, 0.8, 'Encoder1 (ShiftedConv2d)', '[B, 32, 224, 224]', color_encoder)
    y_pos -= 1
    draw_arrow(x_encoder + 1.5, y_pos + 1, x_encoder + 1.5, y_pos + 0.8)

    draw_box(x_encoder, y_pos, 3, 0.8, 'BN + ReLU', '[B, 32, 224, 224]', color_encoder)
    t1_y = y_pos + 0.4  # 保存t1位置
    y_pos -= 1
    draw_arrow(x_encoder + 1.5, y_pos + 1, x_encoder + 1.5, y_pos + 0.8)

    draw_box(x_encoder, y_pos, 3, 0.8, 'MaxPool (2x2)', '[B, 32, 112, 112]', color_pool)
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第2层编码器
    draw_box(x_encoder, y_pos, 3, 0.8, 'Encoder2 (ShiftedConv2d)', '[B, 64, 112, 112]', color_encoder)
    y_pos -= 1
    draw_arrow(x_encoder + 1.5, y_pos + 1, x_encoder + 1.5, y_pos + 0.8)

    draw_box(x_encoder, y_pos, 3, 0.8, 'BN + ReLU', '[B, 64, 112, 112]', color_encoder)
    t2_y = y_pos + 0.4  # 保存t2位置
    y_pos -= 1
    draw_arrow(x_encoder + 1.5, y_pos + 1, x_encoder + 1.5, y_pos + 0.8)

    draw_box(x_encoder, y_pos, 3, 0.8, 'MaxPool (2x2)', '[B, 64, 56, 56]', color_pool)
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第3层编码器
    draw_box(x_encoder, y_pos, 3, 0.8, 'Encoder3 (ShiftedConv2d)', '[B, 128, 56, 56]', color_encoder)
    y_pos -= 1
    draw_arrow(x_encoder + 1.5, y_pos + 1, x_encoder + 1.5, y_pos + 0.8)

    draw_box(x_encoder, y_pos, 3, 0.8, 'BN + ReLU', '[B, 128, 56, 56]', color_encoder)
    t3_y = y_pos + 0.4  # 保存t3位置
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第3到第4层：OverlapPatchEmbed
    draw_box(x_encoder, y_pos, 3, 0.8, 'OverlapPatchEmbed', '[B, 784, 160]', color_pool)
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第4层：StripeConvBlock
    draw_box(x_encoder, y_pos, 3, 0.8, 'StripeConvBlock', '[B, 784, 160]', color_stripe)
    t4_y = y_pos + 0.4  # 保存t4位置
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第4到第5层：OverlapPatchEmbed
    draw_box(x_encoder, y_pos, 3, 0.8, 'OverlapPatchEmbed', '[B, 196, 256]', color_pool)
    y_pos -= 1.2
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos + 0.8)

    # 第5层（Bottleneck）：StripeConvBlock
    draw_box(x_encoder, y_pos, 3, 0.8, 'StripeConvBlock (Bottleneck)', '[B, 196, 256]', color_stripe)
    bottleneck_y = y_pos + 0.4
    y_pos -= 1.2

    # 从编码器到解码器的连接
    draw_arrow(x_encoder + 1.5, y_pos + 1.2, x_encoder + 1.5, y_pos)
    draw_arrow(x_encoder + 1.5, y_pos, x_decoder + 1.5, y_pos)
    draw_arrow(x_decoder + 1.5, y_pos, x_decoder + 1.5, y_pos + 0.8)

    # ==================== 解码器 ====================

    # 第5层解码器
    y_pos_dec = bottleneck_y - 0.4 + 1.2

    # 上采样到第4层
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'OverlapPatchUpsample', '[B, 784, 160]', color_pool)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 跳跃连接 t4
    draw_skip_connection(x_encoder + 3, t4_y, x_decoder, y_pos_dec + 0.4, 't4 (skip)')

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Add (残差) + StripeConvBlock', '[B, 784, 160]', color_decoder)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 上采样到第3层
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'OverlapPatchUpsample', '[B, 128, 56, 56]', color_pool)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 跳跃连接 t3
    draw_skip_connection(x_encoder + 3, t3_y, x_decoder, y_pos_dec + 0.4, 't3 (skip)')

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Add (残差)', '[B, 128, 56, 56]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    # 第3层解码器
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Decoder3 (ShiftedConv2d)', '[B, 64, 56, 56]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'BN + ReLU', '[B, 64, 56, 56]', color_decoder)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 上采样到第2层
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Interpolate (2x)', '[B, 64, 112, 112]', color_pool)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 跳跃连接 t2
    draw_skip_connection(x_encoder + 3, t2_y, x_decoder, y_pos_dec + 0.4, 't2 (skip)')

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Add (残差)', '[B, 64, 112, 112]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    # 第2层解码器
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Decoder2 (ShiftedConv2d)', '[B, 32, 112, 112]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'BN + ReLU', '[B, 32, 112, 112]', color_decoder)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 上采样到第1层
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Interpolate (2x)', '[B, 32, 224, 224]', color_pool)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 跳跃连接 t1
    draw_skip_connection(x_encoder + 3, t1_y, x_decoder, y_pos_dec + 0.4, 't1 (skip)')

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Add (残差)', '[B, 32, 224, 224]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    # 第1层解码器
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Decoder1 (ShiftedConv2d)', '[B, 32, 224, 224]', color_decoder)
    y_pos_dec -= 1
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1, x_decoder + 1.5, y_pos_dec + 0.8)

    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'BN + ReLU', '[B, 32, 224, 224]', color_decoder)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # EdgeEnhancedStripeDecoder
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'EdgeEnhancedStripeDecoder', '[B, 16, 224, 224]', color_stripe)
    y_pos_dec -= 1.2
    draw_arrow(x_decoder + 1.5, y_pos_dec + 1.2, x_decoder + 1.5, y_pos_dec + 0.8)

    # 输出层
    draw_box(x_decoder, y_pos_dec, 3, 0.8, 'Final Conv (1x1)', '[B, 1, 224, 224]', color_output, 11)

    # 添加标题和图例
    ax.text(10, 29.5, 'CustomSymmetricUNet 网络架构图',
           ha='center', va='center', fontsize=16, weight='bold')

    # 图例
    legend_x = 1
    legend_y = 1.5
    legend_items = [
        ('编码器模块', color_encoder),
        ('下采样/上采样', color_pool),
        ('StripeConvBlock', color_stripe),
        ('解码器模块', color_decoder),
        ('跳跃连接', 'white')
    ]

    for i, (label, color) in enumerate(legend_items):
        if color == 'white':
            # 绘制跳跃连接示例
            ax.annotate('', xy=(legend_x + 1.8, legend_y - i*0.5),
                       xytext=(legend_x, legend_y - i*0.5),
                       arrowprops=dict(arrowstyle='->', lw=2, color='red'))
            ax.text(legend_x + 2.2, legend_y - i*0.5, label,
                   va='center', fontsize=10)
        else:
            box = FancyBboxPatch((legend_x, legend_y - i*0.5 - 0.15), 0.5, 0.3,
                                boxstyle="round,pad=0.05",
                                edgecolor='black',
                                facecolor=color)
            ax.add_patch(box)
            ax.text(legend_x + 0.7, legend_y - i*0.5, label,
                   va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('D:/github/DSNet-main/models/UNeXt/network_architecture.png',
                dpi=300, bbox_inches='tight')
    print("网络架构图已保存到: D:/github/DSNet-main/models/UNeXt/network_architecture.png")
    plt.show()


if __name__ == '__main__':
    draw_network_architecture()
