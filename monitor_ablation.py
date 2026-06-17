"""
Ablation Experiment Progress Monitor

Monitors the progress of running ablation experiments and displays
current status, estimated completion time, and intermediate results.

Usage:
    python monitor_ablation.py --results-dir results/ablation_YYYYMMDD_HHMMSS
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime, timedelta


def get_experiment_progress(exp_dir):
    """Get progress information for a single experiment"""
    log_file = exp_dir / 'training_log.json'

    if not log_file.exists():
        return {
            'status': 'not_started',
            'epochs_completed': 0,
            'current_accuracy': None,
            'current_loss': None
        }

    try:
        with open(log_file, 'r') as f:
            log_data = json.load(f)

        if not log_data:
            return {
                'status': 'not_started',
                'epochs_completed': 0,
                'current_accuracy': None,
                'current_loss': None
            }

        latest_epoch = log_data[-1]
        epochs_completed = latest_epoch['epoch']

        # Get accuracy and loss from latest epoch
        if 'val' in latest_epoch and latest_epoch['val']:
            accuracy = latest_epoch['val'].get('accuracy')
            loss = latest_epoch['val'].get('loss')
        elif 'train' in latest_epoch:
            accuracy = latest_epoch['train'].get('accuracy')
            loss = latest_epoch['train'].get('loss')
        else:
            accuracy = None
            loss = None

        return {
            'status': 'running',
            'epochs_completed': epochs_completed,
            'current_accuracy': accuracy,
            'current_loss': loss,
            'timestamp': latest_epoch.get('timestamp', '')
        }

    except Exception as e:
        return {
            'status': 'error',
            'epochs_completed': 0,
            'current_accuracy': None,
            'current_loss': None,
            'error': str(e)
        }


def main():
    parser = argparse.ArgumentParser(description='Monitor ablation experiment progress')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing ablation results')
    parser.add_argument('--total-epochs', type=int, default=20,
                        help='Total epochs per experiment')
    parser.add_argument('--refresh', type=int, default=30,
                        help='Refresh interval in seconds (0 for single check)')

    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return

    # Expected experiments
    experiments = [
        'baseline_static',
        'meta_layerwise',
        'meta_global',
        'meta_lr_only',
        'meta_wd_only'
    ]

    while True:
        # Clear screen (optional)
        # print("\033[2J\033[H")  # ANSI escape code to clear screen

        print("="*70)
        print(f"Ablation Experiment Progress Monitor")
        print(f"Results Directory: {results_dir}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)
        print()

        total_epochs_completed = 0
        total_epochs_expected = len(experiments) * args.total_epochs

        for exp_name in experiments:
            exp_dir = results_dir / exp_name
            progress = get_experiment_progress(exp_dir)

            status_icon = {
                'not_started': '[ ]',
                'running': '[>]',
                'completed': '[+]',
                'error': '[X]'
            }.get(progress['status'], '[?]')

            print(f"{status_icon} {exp_name}")
            print(f"   Status: {progress['status']}")
            print(f"   Epochs: {progress['epochs_completed']}/{args.total_epochs}")

            if progress['current_accuracy'] is not None:
                acc_pct = progress['current_accuracy'] * 100
                print(f"   Accuracy: {acc_pct:.2f}%")

            if progress['current_loss'] is not None:
                print(f"   Loss: {progress['current_loss']:.4f}")

            if progress['status'] == 'error':
                print(f"   Error: {progress.get('error', 'Unknown')}")

            print()

            total_epochs_completed += progress['epochs_completed']

        # Overall progress
        overall_progress = (total_epochs_completed / total_epochs_expected) * 100
        print("-"*70)
        print(f"Overall Progress: {total_epochs_completed}/{total_epochs_expected} epochs ({overall_progress:.1f}%)")

        # Progress bar
        bar_length = 50
        filled_length = int(bar_length * total_epochs_completed / total_epochs_expected)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)
        print(f"[{bar}]")

        # Estimate completion time
        if total_epochs_completed > 0:
            config_file = results_dir / 'config.yaml'
            if config_file.exists():
                import yaml
                with open(config_file, 'r') as f:
                    config = yaml.safe_load(f)
                    start_time_str = config.get('start_time', '')

                    if start_time_str:
                        try:
                            start_time = datetime.fromisoformat(start_time_str)
                            elapsed = datetime.now() - start_time
                            avg_time_per_epoch = elapsed / total_epochs_completed
                            remaining_epochs = total_epochs_expected - total_epochs_completed
                            eta = avg_time_per_epoch * remaining_epochs

                            print(f"\nElapsed Time: {str(elapsed).split('.')[0]}")
                            print(f"Estimated Remaining: {str(eta).split('.')[0]}")
                            print(f"ETA: {(datetime.now() + eta).strftime('%Y-%m-%d %H:%M:%S')}")
                        except Exception:
                            pass

        print("="*70)

        if args.refresh == 0:
            break

        print(f"\nRefreshing in {args.refresh} seconds... (Ctrl+C to exit)")
        time.sleep(args.refresh)


if __name__ == '__main__':
    main()
