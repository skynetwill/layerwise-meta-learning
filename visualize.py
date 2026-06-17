"""
Visualization Generator for Meta-Learning Ablation Studies

Generates publication-quality figures from experiment results.

Usage:
    # Generate all figures from ablation results
    python visualize.py --results-dir results/ablation_20260301_153000 --output-dir figures/

    # Generate specific figure
    python visualize.py --results-dir results/ablation_20260301_153000 --output-dir figures/ --plot performance
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication-quality style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.5)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'


def plot_performance_comparison(summary_csv, output_file):
    """Plot performance comparison bar chart"""
    df = pd.read_csv(summary_csv)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = range(len(df))
    bars = ax.bar(x, df['accuracy'], width=0.6, alpha=0.8, color='steelblue')

    # Highlight best
    best_idx = df['accuracy'].idxmax()
    bars[best_idx].set_color('forestgreen')
    bars[best_idx].set_label('Best')

    ax.set_xticks(x)
    ax.set_xticklabels(df['experiment'], rotation=20, ha='right')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Performance Comparison Across Methods')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")


def plot_training_time_comparison(summary_csv, output_file):
    """Plot training time comparison"""
    df = pd.read_csv(summary_csv)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = range(len(df))
    training_time_min = df['training_time_sec'] / 60

    ax.bar(x, training_time_min, width=0.6, alpha=0.8, color='coral')

    ax.set_xticks(x)
    ax.set_xticklabels(df['experiment'], rotation=20, ha='right')
    ax.set_ylabel('Training Time (minutes)')
    ax.set_title('Training Time Comparison')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")


def plot_ablation_table(summary_csv, output_file):
    """Generate ablation table as image"""
    df = pd.read_csv(summary_csv)

    # Format data
    df_display = df[['experiment', 'accuracy', 'query_loss', 'training_time_sec']].copy()
    df_display['accuracy'] = df_display['accuracy'].apply(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")
    df_display['query_loss'] = df_display['query_loss'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    df_display['training_time_sec'] = df_display['training_time_sec'].apply(lambda x: f"{x/60:.1f} min")

    df_display.columns = ['Experiment', 'Accuracy', 'Query Loss', 'Training Time']

    fig, ax = plt.subplots(figsize=(12, len(df)*0.5 + 1))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(cellText=df_display.values,
                     colLabels=df_display.columns,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(len(df_display.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Highlight best accuracy
    best_idx = df['accuracy'].idxmax()
    for i in range(len(df_display.columns)):
        table[(best_idx+1, i)].set_facecolor('#90EE90')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations from ablation results')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing ablation results')
    parser.add_argument('--output-dir', type=str, default='figures/',
                        help='Output directory for figures')
    parser.add_argument('--plot', type=str, default='all',
                        choices=['all', 'performance', 'time', 'table'],
                        help='Which plot to generate')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find summary CSV
    results_dir = Path(args.results_dir)
    summary_csv = results_dir / 'ablation_summary.csv'

    if not summary_csv.exists():
        print(f"Error: Summary CSV not found at {summary_csv}")
        return

    # Generate plots
    if args.plot in ['all', 'performance']:
        plot_performance_comparison(summary_csv, str(output_dir / 'performance_comparison.png'))

    if args.plot in ['all', 'time']:
        plot_training_time_comparison(summary_csv, str(output_dir / 'training_time_comparison.png'))

    if args.plot in ['all', 'table']:
        plot_ablation_table(summary_csv, str(output_dir / 'ablation_table.png'))

    print(f"\nVisualization complete! Figures saved to: {output_dir}")


if __name__ == '__main__':
    main()
