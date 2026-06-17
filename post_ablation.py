"""
Post-Ablation Processing Pipeline

Automatically executes all post-processing tasks after ablation experiments complete:
1. Generate visualizations
2. Run statistical significance tests
3. Update paper with new results

Usage:
    # Wait for experiments to complete, then run post-processing
    python post_ablation.py --results-dir results/ablation_YYYYMMDD_HHMMSS

    # Dry run (show what would be done without executing)
    python post_ablation.py --results-dir results/ablation_YYYYMMDD_HHMMSS --dry-run
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime


def check_experiments_complete(results_dir, total_epochs=20):
    """Check if all experiments have completed"""
    experiments = [
        'baseline_static',
        'meta_layerwise',
        'meta_global',
        'meta_lr_only',
        'meta_wd_only'
    ]

    completed = []
    incomplete = []

    for exp_name in experiments:
        exp_dir = results_dir / exp_name
        log_file = exp_dir / 'training_log.json'

        if not log_file.exists():
            incomplete.append(f"{exp_name} (not started)")
            continue

        try:
            with open(log_file, 'r') as f:
                log_data = json.load(f)

            if not log_data:
                incomplete.append(f"{exp_name} (no data)")
                continue

            latest_epoch = log_data[-1]
            epochs_done = latest_epoch['epoch']

            if epochs_done >= total_epochs:
                completed.append(exp_name)
            else:
                incomplete.append(f"{exp_name} ({epochs_done}/{total_epochs})")

        except Exception as e:
            incomplete.append(f"{exp_name} (error: {e})")

    return completed, incomplete


def run_visualization(results_dir, output_dir, dry_run=False):
    """Generate visualizations"""
    print("\n" + "="*70)
    print("Step 1: Generating Visualizations")
    print("="*70)

    cmd = [
        sys.executable,
        'visualize.py',
        '--results-dir', str(results_dir),
        '--output-dir', str(output_dir)
    ]

    print(f"Command: {' '.join(cmd)}")

    if dry_run:
        print("[DRY RUN] Skipping execution")
        return True

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print("✓ Visualizations generated successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error generating visualizations: {e}")
        print(e.stderr)
        return False


def run_statistical_test(results_dir, dry_run=False):
    """Run statistical significance tests"""
    print("\n" + "="*70)
    print("Step 2: Statistical Significance Testing")
    print("="*70)

    cmd = [
        sys.executable,
        'statistical_test.py',
        '--results-dir', str(results_dir)
    ]

    print(f"Command: {' '.join(cmd)}")

    if dry_run:
        print("[DRY RUN] Skipping execution")
        return True

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print("✓ Statistical tests completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running statistical tests: {e}")
        print(e.stderr)
        return False


def update_paper_results(results_dir, dry_run=False):
    """Update paper with new experimental results"""
    print("\n" + "="*70)
    print("Step 3: Updating Paper Results")
    print("="*70)

    summary_file = results_dir / 'ablation_summary.csv'

    if not summary_file.exists():
        print(f"✗ Summary file not found: {summary_file}")
        return False

    if dry_run:
        print(f"[DRY RUN] Would update paper/sections/experiments.tex with results from {summary_file}")
        return True

    # Read results
    import pandas as pd
    df = pd.read_csv(summary_file)

    print("\nExperimental Results to Update:")
    print("-" * 70)
    for _, row in df.iterrows():
        acc = row['accuracy']
        loss = row['query_loss'] if 'query_loss' in row else row.get('loss', 'N/A')
        print(f"  {row['experiment']}: {acc:.2f}% accuracy, {loss:.4f} loss")

    # Read current experiments.tex
    experiments_tex = Path('paper/sections/experiments.tex')

    if not experiments_tex.exists():
        print(f"✗ Paper file not found: {experiments_tex}")
        return False

    with open(experiments_tex, 'r', encoding='utf-8') as f:
        content = f.read()

    print(f"\n✓ Read paper file: {experiments_tex}")
    print("\nNOTE: Automatic paper update not implemented yet.")
    print("      Please manually update the following values in paper/sections/experiments.tex:")
    print()

    for _, row in df.iterrows():
        exp_name = row['experiment']
        acc = row['accuracy']
        print(f"      {exp_name}: {acc:.2f}%")

    print("\nYou can also reference the generated figures:")
    print(f"      - figures/performance_comparison.pdf")
    print(f"      - figures/training_time_comparison.pdf")
    print(f"      - figures/ablation_table.png")

    return True


def main():
    parser = argparse.ArgumentParser(description='Post-Ablation Processing Pipeline')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing ablation results')
    parser.add_argument('--output-dir', type=str, default='figures/final',
                        help='Output directory for visualizations')
    parser.add_argument('--total-epochs', type=int, default=20,
                        help='Expected epochs per experiment')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without executing')
    parser.add_argument('--force', action='store_true',
                        help='Run even if experiments are incomplete')

    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return 1

    print("="*70)
    print("Post-Ablation Processing Pipeline")
    print(f"Results Directory: {results_dir}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    # Check if experiments are complete
    completed, incomplete = check_experiments_complete(results_dir, args.total_epochs)

    print("\nExperiment Status:")
    print(f"  ✓ Completed: {len(completed)}/5")
    for exp in completed:
        print(f"      - {exp}")

    if incomplete:
        print(f"  ✗ Incomplete: {len(incomplete)}/5")
        for exp in incomplete:
            print(f"      - {exp}")

    if incomplete and not args.force:
        print("\n⚠️  Warning: Some experiments are incomplete!")
        print("    Use --force to proceed anyway, or wait for experiments to finish.")
        return 1

    # Execute pipeline
    print("\n" + "="*70)
    print("Starting Post-Processing Pipeline")
    print("="*70)

    success = True

    # Step 1: Visualizations
    if not run_visualization(results_dir, args.output_dir, args.dry_run):
        success = False

    # Step 2: Statistical tests
    if not run_statistical_test(results_dir, args.dry_run):
        success = False

    # Step 3: Paper update
    if not update_paper_results(results_dir, args.dry_run):
        success = False

    # Summary
    print("\n" + "="*70)
    print("Pipeline Summary")
    print("="*70)

    if success:
        print("✓ All post-processing tasks completed successfully!")
        print(f"\nOutput locations:")
        print(f"  - Visualizations: {args.output_dir}/")
        print(f"  - Statistical analysis: {results_dir}/statistical_analysis.txt")
        print(f"  - LaTeX table: {results_dir}/statistical_table.tex")
        print(f"\nNext steps:")
        print(f"  1. Review generated figures in {args.output_dir}/")
        print(f"  2. Check statistical analysis results")
        print(f"  3. Update paper/sections/experiments.tex with new results")
        print(f"  4. Recompile paper: cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex")
        return 0
    else:
        print("✗ Some tasks failed. Please check the errors above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
