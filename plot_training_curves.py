"""
Training Curves Visualization for Meta-Learning Experiments

Generates publication-quality training curve plots showing:
- Accuracy evolution over epochs
- Loss evolution over epochs
- Comparison across different methods

Usage:
    python plot_training_curves.py --results-dir results/ablation_YYYYMMDD_HHMMSS --output-dir paper/figures/
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication-quality style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'


def load_training_data(results_dir, experiment_name):
    """Load training log for an experiment"""
    log_file = Path(results_dir) / experiment_name / 'training_log.json'

    if not log_file.exists():
        print(f"Warning: Log file not found: {log_file}")
        return None

    with open(log_file, 'r') as f:
        data = json.load(f)

    epochs = []
    accuracies = []
    losses = []

    for entry in data:
        epochs.append(entry['epoch'])

        # Try to get query/validation accuracy first, fallback to train
        if 'val' in entry and entry['val'] and 'accuracy' in entry['val']:
            acc = entry['val']['accuracy'] * 100  # Convert to percentage
        elif 'query_accuracy' in entry:
            acc = entry['query_accuracy'] * 100
        elif 'train' in entry and 'accuracy' in entry['train']:
            acc = entry['train']['accuracy'] * 100
        else:
            acc = None

        # Try to get query/validation loss first, fallback to train
        if 'val' in entry and entry['val'] and 'loss' in entry['val']:
            loss = entry['val']['loss']
        elif 'query_loss' in entry:
            loss = entry['query_loss']
        elif 'train' in entry and 'loss' in entry['train']:
            loss = entry['train']['loss']
        else:
            loss = None

        accuracies.append(acc)
        losses.append(loss)

    return {
        'epochs': epochs,
        'accuracies': accuracies,
        'losses': losses,
        'name': experiment_name
    }


def plot_accuracy_curves(data_dict, output_file):
    """Plot accuracy evolution curves"""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Define colors and labels
    style_map = {
        'meta_layerwise': {'color': 'forestgreen', 'label': 'LwML (Ours)', 'linewidth': 2.5},
        'meta_lr_only': {'color': 'dodgerblue', 'label': 'LR-only', 'linewidth': 2},
        'meta_wd_only': {'color': 'darkorange', 'label': 'WD-only', 'linewidth': 2},
        'meta_global': {'color': 'red', 'label': 'Global', 'linewidth': 2},
        'baseline_static': {'color': 'gray', 'label': 'Baseline', 'linewidth': 1.5, 'linestyle': '--'}
    }

    for exp_name, data in data_dict.items():
        if data is None:
            continue

        style = style_map.get(exp_name, {'color': 'black', 'label': exp_name, 'linewidth': 1.5})

        # Filter out None values
        epochs = [e for e, a in zip(data['epochs'], data['accuracies']) if a is not None]
        accuracies = [a for a in data['accuracies'] if a is not None]

        if not epochs:
            continue

        ax.plot(epochs, accuracies,
                color=style['color'],
                label=style['label'],
                linewidth=style['linewidth'],
                linestyle=style.get('linestyle', '-'),
                marker='o' if exp_name == 'meta_layerwise' else None,
                markersize=4 if exp_name == 'meta_layerwise' else 0,
                alpha=0.9)

    ax.set_xlabel('Epoch', fontsize=14)
    ax.set_ylabel('Accuracy (%)', fontsize=14)
    ax.set_title('Training Accuracy Evolution', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, shadow=True)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()

    print(f"✓ Saved accuracy curves: {output_file}")


def plot_loss_curves(data_dict, output_file):
    """Plot loss evolution curves"""
    fig, ax = plt.subplots(figsize=(10, 6))

    style_map = {
        'meta_layerwise': {'color': 'forestgreen', 'label': 'LwML (Ours)', 'linewidth': 2.5},
        'meta_lr_only': {'color': 'dodgerblue', 'label': 'LR-only', 'linewidth': 2},
        'meta_wd_only': {'color': 'darkorange', 'label': 'WD-only', 'linewidth': 2},
        'meta_global': {'color': 'red', 'label': 'Global', 'linewidth': 2},
        'baseline_static': {'color': 'gray', 'label': 'Baseline', 'linewidth': 1.5, 'linestyle': '--'}
    }

    for exp_name, data in data_dict.items():
        if data is None:
            continue

        style = style_map.get(exp_name, {'color': 'black', 'label': exp_name, 'linewidth': 1.5})

        # Filter out None values
        epochs = [e for e, l in zip(data['epochs'], data['losses']) if l is not None]
        losses = [l for l in data['losses'] if l is not None]

        if not epochs:
            continue

        ax.plot(epochs, losses,
                color=style['color'],
                label=style['label'],
                linewidth=style['linewidth'],
                linestyle=style.get('linestyle', '-'),
                alpha=0.9)

    ax.set_xlabel('Epoch', fontsize=14)
    ax.set_ylabel('Loss', fontsize=14)
    ax.set_title('Training Loss Evolution', fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, shadow=True)
    ax.grid(alpha=0.3)
    ax.set_yscale('log')  # Log scale for better visualization

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()

    print(f"✓ Saved loss curves: {output_file}")


def plot_combined_curves(data_dict, output_file):
    """Plot accuracy and loss in subplots"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    style_map = {
        'meta_layerwise': {'color': 'forestgreen', 'label': 'LwML (Ours)', 'linewidth': 2.5},
        'meta_lr_only': {'color': 'dodgerblue', 'label': 'LR-only', 'linewidth': 2},
        'meta_wd_only': {'color': 'darkorange', 'label': 'WD-only', 'linewidth': 2},
        'meta_global': {'color': 'red', 'label': 'Global', 'linewidth': 2},
        'baseline_static': {'color': 'gray', 'label': 'Baseline', 'linewidth': 1.5, 'linestyle': '--'}
    }

    # Plot accuracy
    for exp_name, data in data_dict.items():
        if data is None:
            continue

        style = style_map.get(exp_name, {'color': 'black', 'label': exp_name, 'linewidth': 1.5})

        epochs = [e for e, a in zip(data['epochs'], data['accuracies']) if a is not None]
        accuracies = [a for a in data['accuracies'] if a is not None]

        if epochs:
            ax1.plot(epochs, accuracies,
                    color=style['color'],
                    label=style['label'],
                    linewidth=style['linewidth'],
                    linestyle=style.get('linestyle', '-'),
                    alpha=0.9)

    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Accuracy (%)', fontsize=14)
    ax1.set_title('(a) Accuracy Evolution', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', frameon=True, shadow=True, fontsize=10)
    ax1.grid(alpha=0.3)

    # Plot loss
    for exp_name, data in data_dict.items():
        if data is None:
            continue

        style = style_map.get(exp_name, {'color': 'black', 'label': exp_name, 'linewidth': 1.5})

        epochs = [e for e, l in zip(data['epochs'], data['losses']) if l is not None]
        losses = [l for l in data['losses'] if l is not None]

        if epochs:
            ax2.plot(epochs, losses,
                    color=style['color'],
                    label=style['label'],
                    linewidth=style['linewidth'],
                    linestyle=style.get('linestyle', '-'),
                    alpha=0.9)

    ax2.set_xlabel('Epoch', fontsize=14)
    ax2.set_ylabel('Loss', fontsize=14)
    ax2.set_title('(b) Loss Evolution', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', frameon=True, shadow=True, fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()

    print(f"✓ Saved combined curves: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate training curve visualizations')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing ablation results')
    parser.add_argument('--output-dir', type=str, default='paper/figures/',
                        help='Output directory for figures')
    parser.add_argument('--plot-type', type=str, default='all',
                        choices=['all', 'accuracy', 'loss', 'combined'],
                        help='Which plots to generate')

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data for all experiments
    experiments = ['baseline_static', 'meta_layerwise', 'meta_global', 'meta_lr_only', 'meta_wd_only']

    print(f"Loading training data from: {results_dir}")
    data_dict = {}
    for exp in experiments:
        data = load_training_data(results_dir, exp)
        if data is not None:
            data_dict[exp] = data
            print(f"  ✓ Loaded {exp}: {len(data['epochs'])} epochs")
        else:
            print(f"  ✗ Failed to load {exp}")

    if not data_dict:
        print("Error: No training data found!")
        return

    # Generate plots
    if args.plot_type in ['all', 'accuracy']:
        plot_accuracy_curves(data_dict, output_dir / 'training_curves_accuracy.png')

    if args.plot_type in ['all', 'loss']:
        plot_loss_curves(data_dict, output_dir / 'training_curves_loss.png')

    if args.plot_type in ['all', 'combined']:
        plot_combined_curves(data_dict, output_dir / 'training_curves.png')

    print("\n✓ All training curve plots generated successfully!")


if __name__ == '__main__':
    main()
