"""
分层移位策略消融实验 - 结果分析脚本

功能：
- 生成消融实验对比表格
- 绘制性能对比图表
- 生成训练曲线
- 导出LaTeX格式表格
- 统计分析和显著性检验

使用方法：
python analyze_ablation_results.py --test_mode testval
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置matplotlib中文支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class AblationAnalyzer:
    """消融实验结果分析器"""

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

        # 实验ID列表
        exp_ids = ['exp_4_1', 'exp_4_2', 'exp_4_3', 'exp_4_4', 'exp_4_5', 'exp_4_6']

        for exp_id in exp_ids:
            # 读取测试结果
            test_result_path = Path(self.ablation_root_dir) / exp_id.replace('_', '_').replace('exp_', 'exp_') / f'test_results_{self.test_mode}.json'

            # 尝试不同的命名方式
            possible_paths = [
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_baseline" / f'test_results_{self.test_mode}.json',
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_no_shift" / f'test_results_{self.test_mode}.json',
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_uniform_shallow" / f'test_results_{self.test_mode}.json',
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_uniform_mid" / f'test_results_{self.test_mode}.json',
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_uniform_deep" / f'test_results_{self.test_mode}.json',
                Path(self.ablation_root_dir) / f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_encoder_only" / f'test_results_{self.test_mode}.json',
            ]

            # 查找实验目录
            exp_dirs = list(Path(self.ablation_root_dir).glob(f"exp_{exp_id.split('_')[1]}_{exp_id.split('_')[2]}_*"))
            if exp_dirs:
                test_result_path = exp_dirs[0] / f'test_results_{self.test_mode}.json'

            if test_result_path.exists():
                with open(test_result_path, 'r', encoding='utf-8') as f:
                    self.results[exp_id] = json.load(f)
                print(f"✓ 加载 {exp_id}: {self.results[exp_id]['exp_name']}")

                # 加载训练历史
                history_path = test_result_path.parent.parent / 'logs' / 'training_history.json'
                if history_path.exists():
                    with open(history_path, 'r') as f:
                        self.training_histories[exp_id] = json.load(f)
            else:
                print(f"✗ 未找到 {exp_id} 的测试结果")

        print(f"\n成功加载 {len(self.results)} 个实验结果")
        return len(self.results) > 0

    def generate_comparison_table(self, save_path=None):
        """生成对比表格"""
        print("\n" + "=" * 80)
        print("生成对比表格")
        print("=" * 80)

        # 提取数据
        data = []
        for exp_id in sorted(self.results.keys()):
            result = self.results[exp_id]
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
        best_iou_idx = df['IoU'].idxmax()
        best_f1_idx = df['F1'].idxmax()

        # 打印表格
        print("\n消融实验结果对比:")
        print("-" * 120)
        print(f"{'实验ID':<12} {'描述':<30} {'Dice':<12} {'IoU':<12} {'F1':<12} {'Precision':<12} {'Recall':<12}")
        print("-" * 120)

        for idx, row in df.iterrows():
            dice_marker = " ★" if idx == best_dice_idx else "  "
            iou_marker = " ★" if idx == best_iou_idx else "  "
            f1_marker = " ★" if idx == best_f1_idx else "  "

            print(f"{row['实验ID']:<12} {row['描述']:<30} "
                  f"{row['Dice']:.4f}{dice_marker:<6} "
                  f"{row['IoU']:.4f}{iou_marker:<6} "
                  f"{row['F1']:.4f}{f1_marker:<6} "
                  f"{row['Precision']:.4f}{'  ':<6} "
                  f"{row['Recall']:.4f}{'  ':<6}")

        print("-" * 120)

        # 保存CSV
        if save_path:
            csv_path = Path(save_path) / 'comparison_table.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"\n表格已保存: {csv_path}")

        # 生成LaTeX表格
        latex_table = self.generate_latex_table(df)
        if save_path:
            latex_path = Path(save_path) / 'comparison_table.tex'
            with open(latex_path, 'w', encoding='utf-8') as f:
                f.write(latex_table)
            print(f"LaTeX表格已保存: {latex_path}")

        return df

    def generate_latex_table(self, df):
        """生成LaTeX格式表格"""
        latex = "\\begin{table}[htbp]\n"
        latex += "\\centering\n"
        latex += "\\caption{分层移位策略消融实验结果对比}\n"
        latex += "\\label{tab:ablation_shift_strategy}\n"
        latex += "\\begin{tabular}{llcccc}\n"
        latex += "\\hline\n"
        latex += "实验ID & 描述 & Dice & IoU & F1 & Precision \\\\\n"
        latex += "\\hline\n"

        best_dice = df['Dice'].max()
        best_iou = df['IoU'].max()
        best_f1 = df['F1'].max()

        for _, row in df.iterrows():
            exp_id = row['实验ID'].replace('_', '\\_')
            desc = row['描述']

            dice_str = f"\\textbf{{{row['Dice']:.4f}}}" if row['Dice'] == best_dice else f"{row['Dice']:.4f}"
            iou_str = f"\\textbf{{{row['IoU']:.4f}}}" if row['IoU'] == best_iou else f"{row['IoU']:.4f}"
            f1_str = f"\\textbf{{{row['F1']:.4f}}}" if row['F1'] == best_f1 else f"{row['F1']:.4f}"

            latex += f"{exp_id} & {desc} & {dice_str} & {iou_str} & {f1_str} & {row['Precision']:.4f} \\\\\n"

        latex += "\\hline\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"

        return latex

    def plot_metrics_comparison(self, save_path=None):
        """绘制指标对比图"""
        print("\n" + "=" * 80)
        print("绘制指标对比图")
        print("=" * 80)

        # 准备数据
        exp_names = []
        dice_scores = []
        iou_scores = []
        f1_scores = []

        for exp_id in sorted(self.results.keys()):
            result = self.results[exp_id]
            exp_names.append(result['exp_name'].replace('exp_', '').replace('_', ' '))
            dice_scores.append(result['metrics']['dice'])
            iou_scores.append(result['metrics']['iou'])
            f1_scores.append(result['metrics']['f1'])

        # 创建图表
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Dice对比
        axes[0].bar(range(len(exp_names)), dice_scores, color='skyblue', edgecolor='navy')
        axes[0].set_xlabel('Experiment', fontsize=12)
        axes[0].set_ylabel('Dice Score', fontsize=12)
        axes[0].set_title('Dice Score Comparison', fontsize=14, fontweight='bold')
        axes[0].set_xticks(range(len(exp_names)))
        axes[0].set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].set_ylim([min(dice_scores) - 0.05, max(dice_scores) + 0.05])

        # 标注最高值
        max_dice_idx = dice_scores.index(max(dice_scores))
        axes[0].text(max_dice_idx, dice_scores[max_dice_idx] + 0.01, f'{dice_scores[max_dice_idx]:.4f}',
                    ha='center', va='bottom', fontweight='bold', color='red')

        # IoU对比
        axes[1].bar(range(len(exp_names)), iou_scores, color='lightcoral', edgecolor='darkred')
        axes[1].set_xlabel('Experiment', fontsize=12)
        axes[1].set_ylabel('IoU Score', fontsize=12)
        axes[1].set_title('IoU Score Comparison', fontsize=14, fontweight='bold')
        axes[1].set_xticks(range(len(exp_names)))
        axes[1].set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
        axes[1].grid(axis='y', alpha=0.3)
        axes[1].set_ylim([min(iou_scores) - 0.05, max(iou_scores) + 0.05])

        max_iou_idx = iou_scores.index(max(iou_scores))
        axes[1].text(max_iou_idx, iou_scores[max_iou_idx] + 0.01, f'{iou_scores[max_iou_idx]:.4f}',
                    ha='center', va='bottom', fontweight='bold', color='red')

        # F1对比
        axes[2].bar(range(len(exp_names)), f1_scores, color='lightgreen', edgecolor='darkgreen')
        axes[2].set_xlabel('Experiment', fontsize=12)
        axes[2].set_ylabel('F1 Score', fontsize=12)
        axes[2].set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
        axes[2].set_xticks(range(len(exp_names)))
        axes[2].set_xticklabels(exp_names, rotation=45, ha='right', fontsize=9)
        axes[2].grid(axis='y', alpha=0.3)
        axes[2].set_ylim([min(f1_scores) - 0.05, max(f1_scores) + 0.05])

        max_f1_idx = f1_scores.index(max(f1_scores))
        axes[2].text(max_f1_idx, f1_scores[max_f1_idx] + 0.01, f'{f1_scores[max_f1_idx]:.4f}',
                    ha='center', va='bottom', fontweight='bold', color='red')

        plt.tight_layout()

        if save_path:
            fig_path = Path(save_path) / 'metrics_comparison.png'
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

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        for exp_id, history in self.training_histories.items():
            result = self.results[exp_id]
            label = result['exp_name'].replace('exp_', '').replace('_', ' ')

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
            fig_path = Path(save_path) / 'training_curves.png'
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
        report.append("分层移位策略消融实验 - 汇总报告")
        report.append("=" * 80)
        report.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"测试集: {self.test_mode}")
        report.append(f"实验数量: {len(self.results)}")
        report.append("\n" + "=" * 80)
        report.append("关键发现:")
        report.append("=" * 80)

        # 找到最佳和最差
        dice_scores = {exp_id: result['metrics']['dice'] for exp_id, result in self.results.items()}
        best_exp = max(dice_scores, key=dice_scores.get)
        worst_exp = min(dice_scores, key=dice_scores.get)

        report.append(f"\n1. 最佳配置: {self.results[best_exp]['exp_name']}")
        report.append(f"   描述: {self.results[best_exp]['description']}")
        report.append(f"   Dice: {self.results[best_exp]['metrics']['dice']:.4f}")
        report.append(f"   IoU:  {self.results[best_exp]['metrics']['iou']:.4f}")

        report.append(f"\n2. 最差配置: {self.results[worst_exp]['exp_name']}")
        report.append(f"   描述: {self.results[worst_exp]['description']}")
        report.append(f"   Dice: {self.results[worst_exp]['metrics']['dice']:.4f}")
        report.append(f"   IoU:  {self.results[worst_exp]['metrics']['iou']:.4f}")

        improvement = (dice_scores[best_exp] - dice_scores[worst_exp]) / dice_scores[worst_exp] * 100
        report.append(f"\n3. 性能提升: {improvement:.2f}%")

        # 平均性能
        avg_dice = np.mean([result['metrics']['dice'] for result in self.results.values()])
        std_dice = np.std([result['metrics']['dice'] for result in self.results.values()])
        report.append(f"\n4. 平均Dice: {avg_dice:.4f} ± {std_dice:.4f}")

        report.append("\n" + "=" * 80)
        report.append("实验结论:")
        report.append("=" * 80)

        # 分析结论
        if 'exp_4_1' in dice_scores and 'exp_4_2' in dice_scores:
            baseline_dice = dice_scores['exp_4_1']
            no_shift_dice = dice_scores['exp_4_2']
            if baseline_dice > no_shift_dice:
                diff = (baseline_dice - no_shift_dice) / no_shift_dice * 100
                report.append(f"\n- 移位操作有效: 相比无移位，分层移位提升了 {diff:.2f}%")
            else:
                report.append("\n- 移位操作可能无效: 无移位表现更好")

        report_text = "\n".join(report)
        print(report_text)

        if save_path:
            report_path = Path(save_path) / 'summary_report.txt'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"\n报告已保存: {report_path}")

        return report_text


def main():
    parser = argparse.ArgumentParser(description='分层移位策略消融实验 - 结果分析')
    parser.add_argument('--ablation_dir', type=str, default='./ablation_results/shift_strategy',
                       help='消融实验结果目录')
    parser.add_argument('--test_mode', type=str, default='testval',
                       choices=['testval', 'test'],
                       help='测试数据集模式')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录 (默认为ablation_dir/analysis)')

    args = parser.parse_args()

    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = os.path.join(args.ablation_dir, 'analysis')
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建分析器
    analyzer = AblationAnalyzer(args.ablation_dir, args.test_mode)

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
