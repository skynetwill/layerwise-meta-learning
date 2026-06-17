"""
Ablation Study Runner for Few-Shot Learning Meta-Learning

Automates running multiple experiments with different configurations
and collects results for analysis.

Usage:
    # Run all experiments (full training)
    python run_ablation.py --config configs/ablation.yaml

    # Quick test mode (2 epochs)
    python run_ablation.py --config configs/ablation.yaml --quick

    # Specify output directory
    python run_ablation.py --config configs/ablation.yaml --output-dir results/my_ablation
"""

import os
import sys
import argparse
import yaml
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime
import pandas as pd


def load_config(config_file):
    """Load experiment configuration from YAML file"""
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    return config


def build_command(script, base_args, exp_args, exp_dir, common_config):
    """Build command line for running experiment"""
    cmd = [sys.executable, script]

    # Common arguments (only add if the script supports them)
    # Note: train_baseline.py doesn't support --dataset, train_meta.py does
    if 'train_meta.py' in script:
        cmd.extend(['--dataset', common_config['dataset']])

    cmd.extend(['--data-root', common_config['data_root']])
    cmd.extend(['--n-way', str(common_config['n_way'])])
    cmd.extend(['--k-shot', str(common_config['k_shot'])])
    cmd.extend(['--batch-size', str(common_config['batch_size'])])
    cmd.extend(['--epochs', str(common_config['epochs'])])
    cmd.extend(['--num-workers', str(common_config['num_workers'])])
    cmd.extend(['--seed', str(common_config['seed'])])

    # Output directory for this experiment
    cmd.extend(['--log-dir', str(exp_dir)])

    # Experiment-specific arguments
    for key, value in {**base_args, **exp_args}.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f'--{key.replace("_", "-")}')
        else:
            cmd.extend([f'--{key.replace("_", "-")}', str(value)])

    return cmd


def run_command(cmd, exp_name):
    """Execute command and capture output"""
    print(f"\nRunning command: {' '.join(cmd)}\n")
    print(f"[INFO] Experiment {exp_name} started...\n")

    try:
        result = subprocess.run(
            cmd,
            text=True,
            timeout=7200  # 2 hours timeout
        )

        if result.returncode != 0:
            print(f"\n[ERROR] Experiment {exp_name} failed with return code {result.returncode}")
            return result.returncode

        print(f"\n[SUCCESS] Experiment {exp_name} completed successfully")
        return 0

    except subprocess.TimeoutExpired:
        print(f"\n[ERROR] Experiment {exp_name} timed out after 2 hours")
        return -1
    except Exception as e:
        print(f"\n[ERROR] Experiment {exp_name} failed with exception: {e}")
        return -1


def collect_results(exp_dir, exp_name, elapsed_time):
    """Collect results from experiment directory"""
    results = {
        'experiment': exp_name,
        'training_time_sec': elapsed_time,
        'accuracy': None,
        'query_loss': None,
        'success': False,
    }

    # Try to read checkpoint
    checkpoint_file = Path(exp_dir) / 'checkpoints' / 'meta_best.pth'
    if not checkpoint_file.exists():
        checkpoint_file = Path(exp_dir) / 'checkpoints' / 'best.pth'

    if checkpoint_file.exists():
        import torch
        try:
            checkpoint = torch.load(checkpoint_file, map_location='cpu')
            results['accuracy'] = checkpoint.get('val_acc', None)
            results['success'] = True
        except Exception as e:
            print(f"Warning: Could not load checkpoint for {exp_name}: {e}")

    # Try to read training log
    log_file = Path(exp_dir) / 'logs' / 'training_log.json'
    if log_file.exists():
        try:
            with open(log_file, 'r') as f:
                log_data = json.load(f)
            if log_data:
                results['query_loss'] = log_data[-1].get('query_loss', log_data[-1].get('train_loss'))
        except Exception as e:
            print(f"Warning: Could not read log for {exp_name}: {e}")

    return results


def run_ablation_study(config_file, output_dir=None, quick_mode=False):
    """
    Run ablation study with multiple experiments

    Args:
        config_file: Path to YAML configuration file
        output_dir: Output directory for results
        quick_mode: If True, use quick mode settings (2 epochs)

    Returns:
        DataFrame with results summary
    """
    # Load config
    config = load_config(config_file)

    # Apply quick mode overrides
    if quick_mode:
        print("\n[QUICK MODE] Using 2-epoch configuration for fast testing\n")
        for key, value in config.get('quick_mode_overrides', {}).items():
            config[key] = value

    # Create output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/ablation_{timestamp}"

    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(run_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)

    # Run experiments
    results = []
    total_experiments = len(config['experiments'])

    for idx, exp in enumerate(config['experiments'], 1):
        print(f"\n{'='*70}")
        print(f"Experiment {idx}/{total_experiments}: {exp['name']}")
        print(f"{'='*70}\n")

        # Create experiment directory
        exp_dir = run_dir / exp['name']
        exp_dir.mkdir(exist_ok=True)

        # Build command
        cmd = build_command(
            exp['script'],
            exp.get('args', {}),
            {},
            exp_dir,
            config
        )

        # Run experiment
        start_time = time.time()
        returncode = run_command(cmd, exp['name'])
        elapsed_time = time.time() - start_time

        # Collect results
        result = collect_results(exp_dir, exp['name'], elapsed_time)
        result['returncode'] = returncode
        results.append(result)

        # Print summary
        if result['success']:
            print(f"\n[SUCCESS] {exp['name']} completed in {elapsed_time/60:.1f} minutes")
            if result['accuracy']:
                print(f"  Final Accuracy: {result['accuracy']:.2f}%")
        else:
            print(f"\n[FAILED] {exp['name']} - check logs in {exp_dir}")

    # Generate summary
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(run_dir / 'ablation_summary.csv', index=False)

    print(f"\n{'='*70}")
    print(f"Ablation Study Complete!")
    print(f"Results saved to: {run_dir}")
    print(f"{'='*70}\n")

    print("\nSummary:")
    print(summary_df.to_string(index=False))

    return summary_df


def main():
    parser = argparse.ArgumentParser(description='Run ablation study experiments')
    parser.add_argument('--config', type=str, default='configs/ablation.yaml',
                        help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode (2 epochs for testing)')

    args = parser.parse_args()

    # Run ablation study
    run_ablation_study(args.config, args.output_dir, args.quick)


if __name__ == '__main__':
    main()
