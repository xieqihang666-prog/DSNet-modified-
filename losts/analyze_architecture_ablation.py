"""
架构组件消融实验 - 结果分析脚本

功能：
- 生成消融实验对比表格
- 绘制性能对比图表
- 生成训练曲线
- 导出LaTeX格式表格
- 按阶段分析

使用方法：
python analyze_architecture_ablation.py --test_mode testval
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

# 设置matplotlib中文支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ArchitectureAblationAnalyzer:
    """架构消融实验结果分析器"""

    def __init__(self, ablation_root_dir, test_mode='testval'):
        self.ablation_root_dir = ablation_root_dir
        self.test_mode = test_mode
        self.results = {}
        self.training_histories = {}

    def load_results(self):
        """加载所有实验结果"""
        print("=" * 80)
        print("加载实验结果...")
        print("=" * 80)

        ablation_root = Path(self.ablation_root_dir)

        # 遍历所有实验目录
        for exp_dir in ablation_root.glob("exp_*"):
            if not exp_dir.is_dir():
                continue

            exp_name = exp_dir.name
            exp_id = '_'.join(exp_name.split('_')[:3])  # exp_5_1, exp_5_2, etc.

            # 读取测试结果
            test_result_path = exp_dir / f'test_results_{self.test_mode}.json'
            if test_result_path.exists():
                with open(test_result_path, 'r', encoding='utf-8') as f:
                    self.results[exp_id] = json.load(f)
                print(f"✓ 加载 {exp_id}: {self.results[exp_id]['exp_name']}")

                # 加载训练历史
                history_path = exp_dir / 'logs' / 'training_history.json'
                if history_path.exists():
                    with open(history_path, 'r') as f:
                        self.training_histories[exp_id] = json.load(f)

        print(f"\n成功加载 {len(self.results)} 个实验结果")
        return len(self.results) > 0

    def generate_comparison_table(self, save_path=None):
        """生成对比表格"""
        print("\n" + "=" * 80)
        print("生成对比表格")
        print("=" * 80)

        # 按阶段分组
        stage5_results = {k: v for k, v in self.results.items() if k.startswith('exp_5')}
        stage6_results = {k: v for k, v in self.results.items() if k.startswith('exp_6')}
        stage7_results = {k: v for k, v in self.results.items() if k.startswith('exp_7')}

        # 生成三个阶段的表格
        for stage_name, stage_results in [
            ('Stage5_StripeConvBlock', stage5_results),
            ('Stage6_OverlapPatchEmbed', stage6_results),
            ('Stage7_Architecture', stage7_results)
        ]:
            if not stage_results:
                continue

            print(f"\n{stage_name}:")
            print("-" * 80)

            data = []
            for exp_id in sorted(stage_results.keys()):
                result = stage_results[exp_id]
                metrics = result['metrics']

                data.append({
                    '实验ID': exp_id,
                    '实验名称': result['exp_name'],
                    '描述': result['description'],
                    'Dice': metrics['dice'],
                    'IoU': metrics['iou'],
                    'F1': metrics['f1'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'Dice_std': metrics.get('dice_std', 0),
                })

            df = pd.DataFrame(data)

            # 找到最佳结果
            best_dice_idx = df['Dice'].idxmax()

            # 打印表格
            print(f"{'实验ID':<15} {'描述':<40} {'Dice':<12} {'IoU':<12} {'F1':<12}")
            print("-" * 90)

            for idx, row in df.iterrows():
                dice_marker = " ★" if idx == best_dice_idx else "  "
                print(f"{row['实验ID']:<15} {row['描述']:<40} "
                      f"{row['Dice']:.4f}{dice_marker:<6} "
                      f"{row['IoU']:.4f}{'  ':<6} "
                      f"{row['F1']:.4f}{'  ':<6}")

            # 保存CSV
            if save_path:
                csv_path = Path(save_path) / f'{stage_name}_comparison_table.csv'
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"\n表格已保存: {csv_path}")

                # 生成LaTeX表格
                latex_table = self._generate_latex_table(df, stage_name)
                latex_path = Path(save_path) / f'{stage_name}_comparison_table.tex'
                with open(latex_path, 'w', encoding='utf-8') as f:
                    f.write(latex_table)
                print(f"LaTeX表格已保存: {latex_path}")

    def _generate_latex_table(self, df, stage_name):
        """生成LaTeX格式表格"""
        latex = f"\\begin{{table}}[htbp]\n"
        latex += "\\centering\n"
        latex += f"\\caption{{{stage_name} 消融实验结果}}\n"
        latex += f"\\label{{tab:{stage_name.lower()}}}\n"
        latex += "\\begin{tabular}{llcccc}\n"
        latex += "\\hline\n"
        latex += "实验ID & 描述 & Dice & IoU & F1 & Precision \\\\\n"
        latex += "\\hline\n"

        best_dice = df['Dice'].max()

        for _, row in df.iterrows():
            exp_id = row['实验ID'].replace('_', '\\_')
            desc = row['描述'][:30]  # 截断长描述

            dice_str = f"\\textbf{{{row['Dice']:.4f}}}" if row['Dice'] == best_dice else f"{row['Dice']:.4f}"

            latex += f"{exp_id} & {desc} & {dice_str} & {row['IoU']:.4f} & {row['F1']:.4f} & {row['Precision']:.4f} \\\\\n"

        latex += "\\hline\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"

        return latex

    def plot_metrics_comparison(self, save_path=None):
        """绘制指标对比图"""
        print("\n" + "=" * 80)
        print("绘制指标对比图")
        print("=" * 80)

        # 按阶段分组
        stages = {
            'Stage 5': [k for k in sorted(self.results.keys()) if k.startswith('exp_5')],
            'Stage 6': [k for k in sorted(self.results.keys()) if k.startswith('exp_6')],
            'Stage 7': [k for k in sorted(self.results.keys()) if k.startswith('exp_7')]
        }

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        for idx, (stage_name, exp_ids) in enumerate(stages.items()):
            if not exp_ids:
                continue

            exp_names = []
            dice_scores = []

            for exp_id in exp_ids:
                if exp_id in self.results:
                    result = self.results[exp_id]
                    exp_names.append(exp_id)
                    dice_scores.append(result['metrics']['dice'])

            # 绘制柱状图
            x_pos = np.arange(len(exp_names))
            bars = axes[idx].bar(x_pos, dice_scores, color='skyblue', edgecolor='navy', alpha=0.7)

            axes[idx].set_xlabel('Experiment', fontsize=12)
            axes[idx].set_ylabel('Dice Score', fontsize=12)
            axes[idx].set_title(stage_name, fontsize=14, fontweight='bold')
            axes[idx].set_xticks(x_pos)
            axes[idx].set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
            axes[idx].grid(axis='y', alpha=0.3)

            if dice_scores:
                axes[idx].set_ylim([min(dice_scores) - 0.02, max(dice_scores) + 0.02])

                # 标注最高值
                max_idx = dice_scores.index(max(dice_scores))
                axes[idx].text(max_idx, dice_scores[max_idx] + 0.005,
                              f'{dice_scores[max_idx]:.4f}',
                              ha='center', va='bottom', fontweight='bold', color='red', fontsize=10)

        plt.tight_layout()

        if save_path:
            fig_path = Path(save_path) / 'metrics_comparison_by_stage.png'
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {fig_path}")

        plt.close()

    def plot_training_curves(self, save_path=None):
        """绘制训练曲线"""
        if not self.training_histories:
            print("\n警告: 未找到训练历史数据")
            return

        print("\n" + "=" * 80)
        print("绘制训练曲线")
        print("=" * 80)

        # 按阶段分组
        stages = {
            'Stage 5': [k for k in sorted(self.training_histories.keys()) if k.startswith('exp_5')],
            'Stage 6': [k for k in sorted(self.training_histories.keys()) if k.startswith('exp_6')],
            'Stage 7': [k for k in sorted(self.training_histories.keys()) if k.startswith('exp_7')]
        }

        for stage_name, exp_ids in stages.items():
            if not exp_ids:
                continue

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'{stage_name} Training Curves', fontsize=16, fontweight='bold')

            for exp_id in exp_ids:
                history = self.training_histories[exp_id]
                result = self.results[exp_id]
                label = exp_id

                epochs = list(range(1, len(history['train_dice']) + 1))

                # Train Dice
                axes[0, 0].plot(epochs, history['train_dice'], label=label, linewidth=1.5)

                # Val Dice
                axes[0, 1].plot(epochs, history['val_dice'], label=label, linewidth=1.5)

                # Train Loss
                axes[1, 0].plot(epochs, history['train_loss'], label=label, linewidth=1.5)

                # Val Loss
                axes[1, 1].plot(epochs, history['val_loss'], label=label, linewidth=1.5)

            # 设置标题和标签
            axes[0, 0].set_title('Training Dice Score', fontsize=14, fontweight='bold')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Dice Score')
            axes[0, 0].legend(fontsize=8)
            axes[0, 0].grid(alpha=0.3)

            axes[0, 1].set_title('Validation Dice Score', fontsize=14, fontweight='bold')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Dice Score')
            axes[0, 1].legend(fontsize=8)
            axes[0, 1].grid(alpha=0.3)

            axes[1, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend(fontsize=8)
            axes[1, 0].grid(alpha=0.3)

            axes[1, 1].set_title('Validation Loss', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend(fontsize=8)
            axes[1, 1].grid(alpha=0.3)

            plt.tight_layout()

            if save_path:
                fig_path = Path(save_path) / f'{stage_name.replace(" ", "_")}_training_curves.png'
                plt.savefig(fig_path, dpi=300, bbox_inches='tight')
                print(f"训练曲线已保存: {fig_path}")

            plt.close()

    def generate_summary_report(self, save_path=None):
        """生成汇总报告"""
        print("\n" + "=" * 80)
        print("生成汇总报告")
        print("=" * 80)

        report = []
        report.append("=" * 80)
        report.append("架构组件消融实验 - 汇总报告")
        report.append("=" * 80)
        report.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"测试集: {self.test_mode}")
        report.append(f"实验数量: {len(self.results)}")

        # 按阶段分析
        for stage_num, stage_name in [(5, "StripeConvBlock"), (6, "OverlapPatchEmbed"), (7, "全卷积架构")]:
            stage_results = {k: v for k, v in self.results.items() if k.startswith(f'exp_{stage_num}')}

            if not stage_results:
                continue

            report.append(f"\n{'='*80}")
            report.append(f"阶段{stage_num}: {stage_name} 消融")
            report.append(f"{'='*80}")

            # 找到最佳和最差
            dice_scores = {exp_id: result['metrics']['dice'] for exp_id, result in stage_results.items()}
            best_exp = max(dice_scores, key=dice_scores.get)
            worst_exp = min(dice_scores, key=dice_scores.get)

            report.append(f"\n最佳配置: {self.results[best_exp]['exp_name']}")
            report.append(f"  Dice: {self.results[best_exp]['metrics']['dice']:.4f}")
            report.append(f"  描述: {self.results[best_exp]['description']}")

            report.append(f"\n最差配置: {self.results[worst_exp]['exp_name']}")
            report.append(f"  Dice: {self.results[worst_exp]['metrics']['dice']:.4f}")
            report.append(f"  描述: {self.results[worst_exp]['description']}")

            improvement = (dice_scores[best_exp] - dice_scores[worst_exp]) / dice_scores[worst_exp] * 100
            report.append(f"\n性能差距: {improvement:.2f}%")

            # 平均性能
            avg_dice = np.mean(list(dice_scores.values()))
            std_dice = np.std(list(dice_scores.values()))
            report.append(f"平均Dice: {avg_dice:.4f} ± {std_dice:.4f}")

        report_text = "\n".join(report)
        print(report_text)

        if save_path:
            report_path = Path(save_path) / 'summary_report.txt'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"\n报告已保存: {report_path}")

        return report_text


def main():
    parser = argparse.ArgumentParser(description='架构组件消融实验 - 结果分析')
    parser.add_argument('--ablation_dir', type=str, default='./ablation_results/architecture',
                       help='消融实验结果目录')
    parser.add_argument('--test_mode', type=str, default='testval',
                       choices=['testval', 'test'],
                       help='测试数据集模式')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录')

    args = parser.parse_args()

    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = os.path.join(args.ablation_dir, 'analysis')
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建分析器
    analyzer = ArchitectureAblationAnalyzer(args.ablation_dir, args.test_mode)

    # 加载结果
    if not analyzer.load_results():
        print("\n错误: 未找到实验结果，请先运行测试脚本")
        return

    # 生成分析
    analyzer.generate_comparison_table(save_path=args.output_dir)
    analyzer.plot_metrics_comparison(save_path=args.output_dir)
    analyzer.plot_training_curves(save_path=args.output_dir)
    analyzer.generate_summary_report(save_path=args.output_dir)

    print("\n" + "=" * 80)
    print("分析完成!")
    print(f"结果保存在: {args.output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
