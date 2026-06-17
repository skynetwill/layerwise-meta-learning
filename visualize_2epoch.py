"""
根据2-epoch消融实验结果生成论文级可视化图表
"""
import json
import os
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

# 设置字体和样式
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.labelsize'] = 11
matplotlib.rcParams['axes.titlesize'] = 12
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9
matplotlib.rcParams['figure.titlesize'] = 12
matplotlib.rcParams['pdf.fonttype'] = 42  # TrueType fonts
matplotlib.rcParams['ps.fonttype'] = 42

def load_results(base_dir='results/ablation_2epoch_validated'):
    """加载所有实验结果"""
    experiments = {
        'meta_layerwise': 'Meta Layer-wise\\n(LR+WD)',
        'meta_lr_only': 'Meta LR-only',
        'meta_wd_only': 'Meta WD-only',
        'meta_global': 'Meta Global\\n(Shared)',
        'baseline_static': 'Baseline Static'
    }

    results = {}
    for exp_key, exp_label in experiments.items():
        log_file = os.path.join(base_dir, exp_key, 'training_log.json')
        if os.path.exists(log_file):
            with open(log_file) as f:
                data = json.load(f)
            if data:
                last_epoch = data[-1]
                results[exp_label] = {
                    'val_acc': last_epoch['val']['accuracy'] * 100,
                    'val_loss': last_epoch['val']['loss'],
                    'train_acc': last_epoch['train']['accuracy'] * 100,
                    'train_loss': last_epoch['train']['loss']
                }
        else:
            print(f'Warning: No data found for {exp_key}')

    return results

def plot_performance_comparison(results, output_dir='figures/final'):
    """图1: 性能对比柱状图"""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))

    # 准备数据
    methods = list(results.keys())
    accuracies = [results[m]['val_acc'] for m in methods]

    # 设置颜色（突出Meta LR-only）
    colors = ['#3498db', '#e74c3c', '#95a5a6', '#34495e', '#7f8c8d']

    # 绘制柱状图
    bars = ax.bar(range(len(methods)), accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1)

    # 添加数值标签
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.2f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 设置坐标轴
    ax.set_ylabel('Query Set Accuracy (%)', fontweight='bold')
    ax.set_xlabel('Method', fontweight='bold')
    ax.set_title('Ablation Study: Performance Comparison (2 Epochs)', fontweight='bold', pad=15)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha='right')
    ax.set_ylim(0, max(accuracies) + 8)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    # 保存
    for ext in ['png', 'pdf']:
        output_file = os.path.join(output_dir, f'performance_comparison.{ext}')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f'[OK] Saved: {output_file}')

    plt.close()

def plot_ablation_table(results, output_dir='figures/final'):
    """图2: 消融结果表格（图像版）"""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axis('tight')
    ax.axis('off')

    # 准备表格数据
    headers = ['Method', 'Val Accuracy (%)', 'Val Loss', 'Train Accuracy (%)', 'Train Loss']
    table_data = []

    for method, data in results.items():
        row = [
            method,
            f"{data['val_acc']:.2f}",
            f"{data['val_loss']:.4f}",
            f"{data['train_acc']:.2f}",
            f"{data['train_loss']:.4f}"
        ]
        table_data.append(row)

    # 创建表格
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     colWidths=[0.25, 0.18, 0.18, 0.2, 0.19])

    # 设置样式
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # 设置表头样式
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')

    # 突出最佳结果
    best_val_acc_idx = max(range(len(table_data)),
                            key=lambda i: float(table_data[i][1]))
    table[(best_val_acc_idx + 1, 1)].set_facecolor('#d5f4e6')
    table[(best_val_acc_idx + 1, 1)].set_text_props(weight='bold')

    plt.tight_layout()

    # 保存
    output_file = os.path.join(output_dir, 'ablation_table.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f'[OK] Saved: {output_file}')

    plt.close()

def plot_loss_comparison(results, output_dir='figures/final'):
    """图3: Loss对比图"""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))

    # 准备数据
    methods = list(results.keys())
    losses = [results[m]['val_loss'] for m in methods]

    colors = ['#3498db', '#e74c3c', '#95a5a6', '#34495e', '#7f8c8d']

    # 绘制柱状图
    bars = ax.bar(range(len(methods)), losses, color=colors, alpha=0.8, edgecolor='black', linewidth=1)

    # 添加数值标签
    for bar, loss in zip(bars, losses):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                f'{loss:.2f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 设置坐标轴
    ax.set_ylabel('Query Set Loss', fontweight='bold')
    ax.set_xlabel('Method', fontweight='bold')
    ax.set_title('Ablation Study: Loss Comparison (2 Epochs)', fontweight='bold', pad=15)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha='right')
    ax.set_ylim(0, max(losses) + 2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    # 保存
    for ext in ['png', 'pdf']:
        output_file = os.path.join(output_dir, f'loss_comparison.{ext}')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f'[OK] Saved: {output_file}')

    plt.close()

def create_latex_table(results, output_dir='paper'):
    """生成LaTeX格式的结果表格"""
    os.makedirs(output_dir, exist_ok=True)

    latex_content = r"""\begin{table}[t]
\centering
\caption{Ablation Study Results (2-Epoch Training on Synthetic Dataset)}
\label{tab:ablation_results}
\begin{tabular}{lcccc}
\toprule
\textbf{Method} & \textbf{Val Acc (\%)} & \textbf{Val Loss} & \textbf{Train Acc (\%)} & \textbf{Train Loss} \\
\midrule
"""

    for method, data in results.items():
        method_clean = method.replace('\\n', ' ')
        latex_content += f"{method_clean} & {data['val_acc']:.2f} & {data['val_loss']:.4f} & {data['train_acc']:.2f} & {data['train_loss']:.4f} \\\\\n"

    latex_content += r"""\bottomrule
\end{tabular}
\end{table}
"""

    output_file = os.path.join(output_dir, 'ablation_results_table.tex')
    with open(output_file, 'w') as f:
        f.write(latex_content)

    print(f'[OK] Saved LaTeX table: {output_file}')

def main():
    """生成所有可视化"""
    print('=== Generating Visualization for 2-Epoch Ablation Study ===\\n')

    # 加载结果
    results = load_results()
    print(f'Loaded {len(results)} experiment results\\n')

    # 生成图表
    print('Generating figures...')
    plot_performance_comparison(results)
    plot_ablation_table(results)
    plot_loss_comparison(results)
    create_latex_table(results)

    print('\\n=== Summary ===')
    print('Generated:')
    print('  - figures/final/performance_comparison.{png,pdf}')
    print('  - figures/final/ablation_table.png')
    print('  - figures/final/loss_comparison.{png,pdf}')
    print('  - paper/ablation_results_table.tex')
    print('\\nVisualization complete! Ready for paper integration.')

if __name__ == '__main__':
    main()
