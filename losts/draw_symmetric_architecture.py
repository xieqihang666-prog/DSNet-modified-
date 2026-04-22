"""
绘制对称网络架构图工具
======================

支持多种可视化方式：
1. Matplotlib版本（论文级质量）
2. Graphviz版本（自动布局）
3. 导出为draw.io格式（可编辑）
4. 表格式架构图（Markdown）
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
from typing import List, Dict, Tuple

# ============================================================================
# 方法1：Matplotlib绘制对称架构图（推荐用于论文）
# ============================================================================

class SymmetricArchitecturePlotter:
    """使用Matplotlib绘制对称架构图"""

    def __init__(self, figsize=(16, 10)):
        self.fig, self.ax = plt.subplots(1, 1, figsize=figsize)
        self.ax.set_xlim(-1, 11)
        self.ax.set_ylim(-1, 10)
        self.ax.axis('off')

        # 颜色方案
        self.colors = {
            'encoder_conv': '#AED6F1',      # 浅蓝（标准卷积）
            'encoder_block': '#5DADE2',     # 深蓝（Transformer块）
            'bottleneck': '#E74C3C',        # 红色
            'decoder_conv': '#F9E79F',      # 浅黄（标准卷积）
            'decoder_block': '#F39C12',     # 深黄（Transformer块）
            'edge_module': '#52BE80',       # 绿色（创新模块）
            'skip': '#BDC3C7',              # 灰色（跳跃连接）
        }

    def draw_block(self, x, y, width, height, text, color, has_transformer=False):
        """绘制一个模块块"""
        # 主体框
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.1",
            edgecolor='black',
            facecolor=color,
            linewidth=2 if has_transformer else 1.5,
            alpha=0.8
        )
        self.ax.add_patch(box)

        # 文字
        self.ax.text(
            x + width/2, y + height/2, text,
            ha='center', va='center',
            fontsize=9, fontweight='bold' if has_transformer else 'normal',
            wrap=True
        )

        # 如果有Transformer块，添加特殊标记
        if has_transformer:
            star = self.ax.text(
                x + width - 0.15, y + height - 0.15, '⭐',
                fontsize=10, ha='center', va='center'
            )

    def draw_arrow(self, x1, y1, x2, y2, style='solid', color='black', width=2):
        """绘制箭头"""
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='->' if style == 'solid' else '->',
            linestyle='-' if style == 'solid' else '--',
            color=color,
            linewidth=width,
            mutation_scale=20,
            alpha=0.7 if style == 'dashed' else 1.0
        )
        self.ax.add_patch(arrow)

    def draw_pooling(self, x, y, text='Pool'):
        """绘制池化层标记"""
        circle = Circle((x, y), 0.2, color='lightgray', ec='black', linewidth=1.5)
        self.ax.add_patch(circle)
        self.ax.text(x, y, text, ha='center', va='center', fontsize=7)

    def draw_complete_architecture(self):
        """绘制完整的对称架构"""

        # ============ 左侧：编码器路径 ============
        encoder_x = 1
        encoder_stages = [
            {'y': 8, 'text': 'E1\nShiftedConv\n[16, H/2]', 'has_block': False},
            {'y': 6.5, 'text': 'E2\nShiftedConv\n[32, H/4]', 'has_block': False},
            {'y': 5, 'text': 'E3\nShiftedConv\n[128, H/8]', 'has_block': False},
            {'y': 3.5, 'text': 'E4\nPatchEmbed\n+ ConvBlock\n[160, H/16]', 'has_block': True},
        ]

        # 绘制编码器
        for i, stage in enumerate(encoder_stages):
            self.draw_block(
                encoder_x, stage['y'], 1.5, 1,
                stage['text'],
                self.colors['encoder_block'] if stage['has_block'] else self.colors['encoder_conv'],
                has_transformer=stage['has_block']
            )

            # 绘制下采样箭头和池化
            if i < len(encoder_stages) - 1:
                self.draw_arrow(
                    encoder_x + 0.75, stage['y'],
                    encoder_x + 0.75, encoder_stages[i+1]['y'] + 1,
                    style='solid', color='blue', width=2
                )
                self.draw_pooling(encoder_x + 0.75, stage['y'] - 0.3, '↓2x')

        # ============ 中间：瓶颈层 ============
        bottleneck_y = 2
        self.draw_block(
            4, bottleneck_y, 2, 1,
            'Bottleneck\nPatchEmbed + ConvBlock\n[256, H/32]',
            self.colors['bottleneck'],
            has_transformer=True
        )

        # 编码器到瓶颈的连接
        self.draw_arrow(
            encoder_x + 0.75, encoder_stages[-1]['y'],
            4, bottleneck_y + 1,
            style='solid', color='blue', width=2
        )
        self.draw_pooling(3, 2.5, '↓2x')

        # ============ 右侧：解码器路径 ============
        decoder_x = 8.5
        decoder_stages = [
            {'y': 3.5, 'text': 'D4\nConv + Upsample\n+ ConvBlock\n[160, H/16]', 'has_block': True},
            {'y': 5, 'text': 'D3\nConv + Upsample\n+ ConvBlock\n[128, H/8]', 'has_block': True},
            {'y': 6.5, 'text': 'D2\nDecoder3\n[32, H/4]', 'has_block': False},
            {'y': 8, 'text': 'D1\nDecoder4\n[16, H/2]', 'has_block': False},
        ]

        # 绘制解码器
        for i, stage in enumerate(decoder_stages):
            self.draw_block(
                decoder_x, stage['y'], 1.5, 1,
                stage['text'],
                self.colors['decoder_block'] if stage['has_block'] else self.colors['decoder_conv'],
                has_transformer=stage['has_block']
            )

            # 绘制上采样箭头
            if i < len(decoder_stages) - 1:
                self.draw_arrow(
                    decoder_x + 0.75, stage['y'] + 1,
                    decoder_x + 0.75, decoder_stages[i+1]['y'],
                    style='solid', color='orange', width=2
                )
                self.draw_pooling(decoder_x + 0.75, stage['y'] + 1.3, '↑2x')

        # 瓶颈到解码器的连接
        self.draw_arrow(
            6, bottleneck_y + 0.5,
            decoder_x, decoder_stages[0]['y'] + 0.5,
            style='solid', color='orange', width=2
        )
        self.draw_pooling(7, 2.5, '↑2x')

        # ============ 跳跃连接（Skip Connections） ============
        skip_connections = [
            (encoder_x + 1.5, encoder_stages[0]['y'] + 0.5, decoder_x, decoder_stages[3]['y'] + 0.5, 't1'),
            (encoder_x + 1.5, encoder_stages[1]['y'] + 0.5, decoder_x, decoder_stages[2]['y'] + 0.5, 't2'),
            (encoder_x + 1.5, encoder_stages[2]['y'] + 0.5, decoder_x, decoder_stages[1]['y'] + 0.5, 't3'),
            (encoder_x + 1.5, encoder_stages[3]['y'] + 0.5, decoder_x, decoder_stages[0]['y'] + 0.5, 't4'),
        ]

        for x1, y1, x2, y2, label in skip_connections:
            # 绘制弧形跳跃连接
            self.draw_arrow(x1, y1, x2, y2, style='dashed', color=self.colors['skip'], width=1.5)
            # 添加标签
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            self.ax.text(mid_x, mid_y + 0.2, label, fontsize=8, color='gray',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # ============ 边缘增强解码器 ============
        edge_y = 8
        self.draw_block(
            decoder_x, edge_y + 1.5, 1.5, 1.2,
            'EdgeEnhanced\nStripeDecoder\n[16, H]',
            self.colors['edge_module'],
            has_transformer=False
        )

        # D1到EdgeDecoder的连接
        self.draw_arrow(
            decoder_x + 0.75, decoder_stages[3]['y'] + 1,
            decoder_x + 0.75, edge_y + 1.5,
            style='solid', color='green', width=2
        )
        self.draw_pooling(decoder_x + 0.75, edge_y + 1.2, '↑2x')

        # ============ 输入输出 ============
        # 输入
        self.draw_block(
            encoder_x, 9.2, 1.5, 0.6,
            'Input [3, H, W]',
            'lightgray',
            has_transformer=False
        )
        self.draw_arrow(encoder_x + 0.75, 9.2, encoder_x + 0.75, encoder_stages[0]['y'] + 1)

        # 输出
        self.draw_block(
            decoder_x, edge_y + 2.8, 1.5, 0.6,
            'Output [1, H, W]',
            'lightgray',
            has_transformer=False
        )
        self.draw_arrow(decoder_x + 0.75, edge_y + 2.7, decoder_x + 0.75, edge_y + 2.8)

        # ============ 添加图例 ============
        legend_elements = [
            mpatches.Patch(facecolor=self.colors['encoder_conv'], edgecolor='black', label='Encoder (Standard Conv)'),
            mpatches.Patch(facecolor=self.colors['encoder_block'], edgecolor='black', label='Encoder (+ ConvBlock)', linewidth=2),
            mpatches.Patch(facecolor=self.colors['bottleneck'], edgecolor='black', label='Bottleneck', linewidth=2),
            mpatches.Patch(facecolor=self.colors['decoder_block'], edgecolor='black', label='Decoder (+ ConvBlock)', linewidth=2),
            mpatches.Patch(facecolor=self.colors['decoder_conv'], edgecolor='black', label='Decoder (Standard Conv)'),
            mpatches.Patch(facecolor=self.colors['edge_module'], edgecolor='black', label='Edge Enhanced Module'),
            mpatches.Patch(facecolor='none', edgecolor=self.colors['skip'], linestyle='--', label='Skip Connection'),
        ]
        self.ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.9)

        # ============ 添加标题和注释 ============
        self.ax.text(5, 9.7, 'UNeXt-Stripe-MultiScale Architecture',
                    ha='center', fontsize=16, fontweight='bold')

        # 添加对称轴提示
        self.ax.axvline(x=5, color='red', linestyle=':', linewidth=1, alpha=0.3)
        self.ax.text(5, 0.5, 'Symmetry Axis', ha='center', fontsize=8,
                    color='red', style='italic')

        # 标注不对称的地方
        self.ax.text(5, 7.5, '⚠️ Asymmetric Region', ha='center', fontsize=9,
                    color='red', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

        plt.tight_layout()

    def save(self, filename='architecture_symmetric.png', dpi=300):
        """保存图片"""
        plt.savefig(filename, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"✓ 对称架构图已保存: {filename}")


# ============================================================================
# 方法2：Graphviz绘制（自动布局）
# ============================================================================

def generate_graphviz_code():
    """生成Graphviz DOT代码"""

    dot_code = '''
digraph UNeXtStripe {
    // 全局设置
    graph [rankdir=TB, splines=ortho, nodesep=0.5, ranksep=0.8, fontname="Arial"];
    node [fontname="Arial", fontsize=10];
    edge [fontname="Arial"];

    // 输入
    input [label="Input\\n[3, H, W]", shape=ellipse, style=filled, fillcolor=lightgray];

    // 编码器
    subgraph cluster_encoder {
        label="Encoder";
        style=filled;
        fillcolor=lightblue;

        e1 [label="E1\\nShiftedConv\\n[16, H/2]", shape=box, style="rounded,filled", fillcolor=skyblue];
        e2 [label="E2\\nShiftedConv\\n[32, H/4]", shape=box, style="rounded,filled", fillcolor=skyblue];
        e3 [label="E3\\nShiftedConv\\n[128, H/8]", shape=box, style="rounded,filled", fillcolor=skyblue];
        e4 [label="E4\\nPatchEmbed\\n+ ConvBlock ⭐\\n[160, H/16]", shape=box, style="rounded,filled", fillcolor=steelblue, penwidth=2];

        e1 -> e2 [label="↓2x"];
        e2 -> e3 [label="↓2x"];
        e3 -> e4 [label="↓2x"];
    }

    // 瓶颈
    bn [label="Bottleneck\\nPatchEmbed\\n+ ConvBlock ⭐\\n[256, H/32]", shape=box, style="rounded,filled", fillcolor=tomato, penwidth=3];

    // 解码器
    subgraph cluster_decoder {
        label="Decoder";
        style=filled;
        fillcolor=lightyellow;

        d4 [label="D4\\nConv + Upsample\\n+ ConvBlock ⭐\\n[160, H/16]", shape=box, style="rounded,filled", fillcolor=gold, penwidth=2];
        d3 [label="D3\\nConv + Upsample\\n+ ConvBlock ⭐\\n[128, H/8]", shape=box, style="rounded,filled", fillcolor=gold, penwidth=2];
        d2 [label="D2\\nDecoder3\\n[32, H/4]", shape=box, style="rounded,filled", fillcolor=khaki];
        d1 [label="D1\\nDecoder4\\n[16, H/2]", shape=box, style="rounded,filled", fillcolor=khaki];

        d4 -> d3 [label="↑2x"];
        d3 -> d2 [label="↑2x"];
        d2 -> d1 [label="↑2x"];
    }

    // 边缘增强模块
    edge_module [label="EdgeEnhanced\\nStripeDecoder\\n[16, H]", shape=box, style="rounded,filled", fillcolor=lightgreen, penwidth=2];

    // 输出
    output [label="Output\\n[1, H, W]", shape=ellipse, style=filled, fillcolor=lightgreen];

    // 主路径
    input -> e1;
    e4 -> bn [label="↓2x"];
    bn -> d4 [label="↑2x"];
    d1 -> edge_module [label="↑2x"];
    edge_module -> output;

    // 跳跃连接（虚线）
    e1 -> d1 [style=dashed, color=gray, constraint=false, label="skip t1"];
    e2 -> d2 [style=dashed, color=gray, constraint=false, label="skip t2"];
    e3 -> d3 [style=dashed, color=gray, constraint=false, label="skip t3"];
    e4 -> d4 [style=dashed, color=gray, constraint=false, label="skip t4"];
}
'''

    output_path = 'D:/github/DSNet-main/architecture_graphviz.dot'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(dot_code)

    print(f"✓ Graphviz代码已保存: {output_path}")
    print("  使用方法: dot -Tpng architecture_graphviz.dot -o architecture_graphviz.png")
    print("  或在线编辑: https://dreampuf.github.io/GraphvizOnline/")


# ============================================================================
# 方法3：绘制详细的EdgeEnhancedDecoder内部结构
# ============================================================================

def draw_edge_decoder_detail():
    """绘制EdgeEnhancedDecoder的详细结构"""

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # 输入
    input_box = FancyBboxPatch((4, 8.5), 2, 0.8, boxstyle="round,pad=0.1",
                               edgecolor='black', facecolor='lightblue', linewidth=2)
    ax.add_patch(input_box)
    ax.text(5, 8.9, 'Input\n[B, 16, H/2, W/2]', ha='center', va='center', fontsize=10, fontweight='bold')

    # 三个分支
    branches = [
        {'x': 1, 'y': 6, 'label': 'Main Branch\n3x3 Conv\nBN + ReLU', 'color': '#AED6F1'},
        {'x': 4, 'y': 6, 'label': 'Sobel Edge\nSobel-X\nSobel-Y', 'color': '#F9E79F'},
        {'x': 7, 'y': 6, 'label': 'HighFreq\n1x1 Conv\n1x1 Conv', 'color': '#D5F4E6'},
    ]

    for branch in branches:
        box = FancyBboxPatch((branch['x'], branch['y']), 1.5, 1.2,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=branch['color'], linewidth=1.5)
        ax.add_patch(box)
        ax.text(branch['x'] + 0.75, branch['y'] + 0.6, branch['label'],
               ha='center', va='center', fontsize=9)

        # 从输入到分支的箭头
        arrow = FancyArrowPatch((5, 8.5), (branch['x'] + 0.75, branch['y'] + 1.2),
                               arrowstyle='->', linewidth=2, color='black', mutation_scale=20)
        ax.add_patch(arrow)

    # Concat节点
    concat_box = FancyBboxPatch((3.5, 4.5), 3, 0.8,
                               boxstyle="round,pad=0.1",
                               edgecolor='black', facecolor='#E8DAEF', linewidth=2)
    ax.add_patch(concat_box)
    ax.text(5, 4.9, 'Concatenate\n[B, 48, H/2, W/2]', ha='center', va='center', fontsize=10, fontweight='bold')

    # 分支到Concat的箭头
    for branch in branches:
        arrow = FancyArrowPatch((branch['x'] + 0.75, branch['y']), (5, 5.3),
                               arrowstyle='->', linewidth=2, color='black', mutation_scale=20)
        ax.add_patch(arrow)

    # Channel Attention
    attention_box = FancyBboxPatch((3.5, 3), 3, 1,
                                  boxstyle="round,pad=0.1",
                                  edgecolor='red', facecolor='#FADBD8', linewidth=2)
    ax.add_patch(attention_box)
    ax.text(5, 3.5, 'Channel Attention\nGAP → Conv → Sigmoid\n[B, 48, 1, 1]',
           ha='center', va='center', fontsize=10, fontweight='bold')

    arrow = FancyArrowPatch((5, 4.5), (5, 4),
                           arrowstyle='->', linewidth=2, color='red', mutation_scale=20)
    ax.add_patch(arrow)

    # Element-wise Multiply
    multiply_box = FancyBboxPatch((3.5, 1.5), 3, 0.8,
                                 boxstyle="round,pad=0.1",
                                 edgecolor='black', facecolor='#D5F4E6', linewidth=2)
    ax.add_patch(multiply_box)
    ax.text(5, 1.9, 'Element-wise Multiply ⊗\n[B, 48, H/2, W/2]',
           ha='center', va='center', fontsize=10, fontweight='bold')

    arrow = FancyArrowPatch((5, 3), (5, 2.3),
                           arrowstyle='->', linewidth=2, color='black', mutation_scale=20)
    ax.add_patch(arrow)

    # Fusion
    fusion_box = FancyBboxPatch((3.5, 0.2), 3, 0.8,
                               boxstyle="round,pad=0.1",
                               edgecolor='black', facecolor='#52BE80', linewidth=2)
    ax.add_patch(fusion_box)
    ax.text(5, 0.6, 'Fusion Conv\n3x3 Conv + BN + ReLU\n[B, 16, H/2, W/2]',
           ha='center', va='center', fontsize=10, fontweight='bold')

    arrow = FancyArrowPatch((5, 1.5), (5, 1),
                           arrowstyle='->', linewidth=2, color='green', mutation_scale=20)
    ax.add_patch(arrow)

    # 标题
    ax.text(5, 9.7, 'EdgeEnhancedStripeDecoder - Detailed Structure',
           ha='center', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('D:/github/DSNet-main/edge_decoder_detail.png', dpi=300, bbox_inches='tight')
    print("✓ EdgeDecoder详细结构图已保存: edge_decoder_detail.png")


# ============================================================================
# 方法4：生成Markdown表格式架构
# ============================================================================

def generate_markdown_table():
    """生成Markdown表格式架构"""

    markdown = """
# UNeXt-Stripe-MultiScale 架构表格

## 完整架构对称性分析

| 阶段 | 编码器 (Encoder) | 参数 | 解码器 (Decoder) | 参数 | 对称性 |
|------|-----------------|------|-----------------|------|--------|
| **输入** | Input | [B, 3, H, W] | - | - | - |
| **Stage 1** | ShiftedConv(shallow) + Pool | [B, 16, H/2, W/2] | Decoder4 + Upsample | [B, 16, H/2, W/2] | ❌ 不对称 |
| **Stage 2** | ShiftedConv(shallow) + Pool | [B, 32, H/4, W/4] | Decoder3 + Upsample | [B, 32, H/4, W/4] | ❌ 不对称 |
| **Stage 3** | ShiftedConv(mid) + Pool | [B, 128, H/8, W/8] | Conv + ConvBlock(deep) + Upsample | [B, 128, H/8, W/8] | ⚠️ 部分对称 |
| **Stage 4** | PatchEmbed(mid) + ConvBlock(deep) | [B, 160, H/16, W/16] | Conv + ConvBlock(deeper) + Upsample | [B, 160, H/16, W/16] | ✅ 对称 |
| **Bottleneck** | PatchEmbed(deep) + ConvBlock(deeper) | [B, 256, H/32, W/32] | - | - | - |
| **输出** | - | - | EdgeEnhancedDecoder | [B, 1, H, W] | - |

## 模块复杂度对比

| 阶段 | 编码器操作 | 解码器操作 | 复杂度比 (E:D) |
|------|-----------|-----------|---------------|
| Stage 1 | Conv | Conv | 1:1 ✅ |
| Stage 2 | Conv | Conv | 1:1 ✅ |
| Stage 3 | Conv | Conv + ConvBlock | 1:3 ❌ |
| Stage 4 | Conv + ConvBlock | Conv + ConvBlock | 1:1 ✅ |

## 跳跃连接 (Skip Connections)

| 连接 | 源 | 目标 | 维度 |
|------|-----|------|------|
| t1 | E1 | D1 | [16, H/2, W/2] |
| t2 | E2 | D2 | [32, H/4, W/4] |
| t3 | E3 | D3 | [128, H/8, W/8] |
| t4 | E4 | D4 | [160, H/16, W/16] |

## EdgeEnhancedStripeDecoder 内部结构

| 分支 | 操作 | 输出维度 |
|------|------|---------|
| Main | 3x3 Conv + BN + ReLU | [B, 16, H/2, W/2] |
| Sobel-X | Sobel卷积 (X方向) | [B, 8, H/2, W/2] |
| Sobel-Y | Sobel卷积 (Y方向) | [B, 8, H/2, W/2] |
| HighFreq | 1x1 Conv → 1x1 Conv | [B, 16, H/2, W/2] |
| **Concat** | Concatenate all | [B, 48, H/2, W/2] |
| **Attention** | GAP + Conv + Sigmoid | [B, 48, 1, 1] |
| **Fusion** | 3x3 Conv + BN + ReLU | [B, 16, H/2, W/2] |

## 总结

- **对称性得分**: 50% (2/4 stages)
- **不对称原因**: E1, E2缺少ConvBlock; E3只在Decoder有ConvBlock
- **创新点**: EdgeEnhancedStripeDecoder (边缘增强 + 通道注意力)
"""

    output_path = 'D:/github/DSNet-main/architecture_table.md'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(markdown)

    print(f"✓ Markdown表格已保存: {output_path}")


# ============================================================================
# 主程序
# ============================================================================

def main():
    """主函数 - 生成所有可视化"""

    print("\n" + "="*70)
    print("UNeXt-Stripe 对称架构可视化工具")
    print("="*70)

    print("\n【方法1】生成Matplotlib版本（论文级质量）...")
    plotter = SymmetricArchitecturePlotter(figsize=(16, 10))
    plotter.draw_complete_architecture()
    plotter.save('D:/github/DSNet-main/architecture_symmetric.png', dpi=300)

    print("\n【方法2】生成Graphviz代码（自动布局）...")
    generate_graphviz_code()

    print("\n【方法3】绘制EdgeDecoder详细结构...")
    draw_edge_decoder_detail()

    print("\n【方法4】生成Markdown表格...")
    generate_markdown_table()

    print("\n" + "="*70)
    print("✅ 所有架构图已生成完成！")
    print("="*70)
    print("\n生成的文件:")
    print("  1. architecture_symmetric.png - 完整对称架构图（Matplotlib）")
    print("  2. architecture_graphviz.dot - Graphviz源代码")
    print("  3. edge_decoder_detail.png - EdgeDecoder详细结构")
    print("  4. architecture_table.md - Markdown表格式架构")

    print("\n💡 使用建议:")
    print("  - 论文/PPT: 使用 architecture_symmetric.png")
    print("  - 在线编辑: 使用 Graphviz代码 https://dreampuf.github.io/GraphvizOnline/")
    print("  - 技术文档: 使用 architecture_table.md")
    print("  - 模块细节: 使用 edge_decoder_detail.png")

    print("\n🎨 自定义方法:")
    print("  1. 修改 colors 字典更改颜色方案")
    print("  2. 调整 figsize 改变图片大小")
    print("  3. 修改 dpi 提高图片质量（推荐300-600）")


if __name__ == '__main__':
    main()
