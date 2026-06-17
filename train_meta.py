"""
Meta-Learning Training Script for Few-Shot Learning

Implements bilevel optimization (MAML-style) with layer-wise adaptive hyperparameters.
Uses LayerWiseMetaLearner to learn optimal learning rates and weight decay for each layer.

Training Flow:
    1. Inner loop: Fast adaptation on support set (K gradient steps)
    2. Outer loop: Meta-gradient computation on query set
    3. Meta-optimizer: Update layer-wise learning rates and weight decay

Usage:
    # Train with default config
    python train_meta.py

    # Train with custom config
    python train_meta.py --config configs/meta.yaml

    # Train with command-line overrides
    python train_meta.py --epochs 100 --inner-steps 5 --outer-lr 0.001

    # Resume training
    python train_meta.py --resume checkpoints/meta_latest.pth
"""

import os
import sys
import argparse
import yaml
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.backbone import ResNet12
from models.meta_gradient import LayerWiseMetaLearner
from utils.dataloader import get_dataloader
from utils.metrics import compute_accuracy, format_accuracy_with_ci
from utils.checkpoint import save_checkpoint, load_checkpoint


def get_args():
    """Parse command-line arguments and load configuration"""
    parser = argparse.ArgumentParser(description='Meta-Learning Training for Few-Shot Learning')

    # Configuration file
    parser.add_argument('--config', type=str, default='configs/meta.yaml',
                        help='Path to configuration file')

    # Data arguments
    parser.add_argument('--dataset', type=str, choices=['miniimagenet', 'synthetic'],
                        help='Dataset to use')
    parser.add_argument('--data-root', type=str,
                        help='Root directory of dataset')
    parser.add_argument('--n-way', type=int,
                        help='Number of classes per task (N-way)')
    parser.add_argument('--k-shot', type=int,
                        help='Number of support samples per class (K-shot)')
    parser.add_argument('--query-size', type=int,
                        help='Number of query samples per class')
    parser.add_argument('--batch-size', type=int,
                        help='Number of tasks per batch')

    # Model arguments
    parser.add_argument('--backbone', type=str, choices=['resnet12'],
                        help='Backbone architecture')
    parser.add_argument('--num-classes', type=int,
                        help='Number of output classes (should match n-way)')

    # Meta-learning arguments
    parser.add_argument('--inner-steps', type=int,
                        help='Number of inner loop gradient steps')
    parser.add_argument('--inner-lr-init', type=float,
                        help='Initial meta-learning rate for all layers')
    parser.add_argument('--inner-wd-init', type=float,
                        help='Initial meta-weight decay for all layers')
    parser.add_argument('--lr-bounds', type=float, nargs=2,
                        help='Learning rate bounds (min max)')
    parser.add_argument('--wd-bounds', type=float, nargs=2,
                        help='Weight decay bounds (min max)')

    # Outer loop optimization
    parser.add_argument('--outer-lr', type=float,
                        help='Learning rate for meta-optimizer')
    parser.add_argument('--first-order', action='store_true',
                        help='Use first-order approximation (FOMAML)')

    # Meta-learning variants (for ablation studies)
    parser.add_argument('--global-mode', action='store_true',
                        help='Use global adaptation (all layers share one LR/WD)')
    parser.add_argument('--learn-lr', action='store_true', default=None,
                        help='Learn layer-wise learning rates (default: True)')
    parser.add_argument('--learn-wd', action='store_true', default=None,
                        help='Learn layer-wise weight decay (default: True)')
    parser.add_argument('--no-learn-lr', dest='learn_lr', action='store_false',
                        help='Fix learning rates (do not learn)')
    parser.add_argument('--no-learn-wd', dest='learn_wd', action='store_false',
                        help='Fix weight decay (do not learn)')

    # Training arguments
    parser.add_argument('--epochs', type=int,
                        help='Number of training epochs')
    parser.add_argument('--grad-clip', type=float,
                        help='Gradient clipping threshold')
    parser.add_argument('--num-workers', type=int,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int,
                        help='Random seed for reproducibility')

    # Logging and checkpointing
    parser.add_argument('--log-dir', type=str,
                        help='Directory for logs')
    parser.add_argument('--tensorboard', action='store_true',
                        help='Enable TensorBoard logging')
    parser.add_argument('--save-interval', type=int,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str,
                        help='Path to checkpoint to resume from')

    # Debug mode
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode (print meta-gradients)')

    args = parser.parse_args()

    # Load config file
    config = {}
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)

    # Override config with command-line arguments
    for key, value in vars(args).items():
        if value is not None and key != 'config':
            config[key] = value

    # Convert to namespace
    args = argparse.Namespace(**config)

    # Set defaults if not specified
    if not hasattr(args, 'dataset'):
        args.dataset = 'synthetic'
    if not hasattr(args, 'data_root'):
        args.data_root = 'data_synthetic' if args.dataset == 'synthetic' else 'data'
    if not hasattr(args, 'n_way'):
        args.n_way = 5
    if not hasattr(args, 'k_shot'):
        args.k_shot = 1
    if not hasattr(args, 'query_size'):
        args.query_size = 15
    if not hasattr(args, 'batch_size'):
        args.batch_size = 4
    if not hasattr(args, 'backbone'):
        args.backbone = 'resnet12'
    if not hasattr(args, 'num_classes'):
        args.num_classes = args.n_way
    if not hasattr(args, 'inner_steps'):
        args.inner_steps = 5
    if not hasattr(args, 'inner_lr_init'):
        args.inner_lr_init = 0.01
    if not hasattr(args, 'inner_wd_init'):
        args.inner_wd_init = 5e-4
    if not hasattr(args, 'lr_bounds'):
        args.lr_bounds = (1e-5, 0.5)
    if not hasattr(args, 'wd_bounds'):
        args.wd_bounds = (0.0, 1e-2)
    if not hasattr(args, 'outer_lr'):
        args.outer_lr = 0.001
    if not hasattr(args, 'first_order'):
        args.first_order = False
    if not hasattr(args, 'global_mode'):
        args.global_mode = False
    if not hasattr(args, 'learn_lr'):
        args.learn_lr = True
    if not hasattr(args, 'learn_wd'):
        args.learn_wd = True
    if not hasattr(args, 'epochs'):
        args.epochs = 100
    if not hasattr(args, 'grad_clip'):
        args.grad_clip = 10.0
    if not hasattr(args, 'num_workers'):
        args.num_workers = 0
    if not hasattr(args, 'seed'):
        args.seed = 42
    if not hasattr(args, 'log_dir'):
        args.log_dir = 'logs'
    if not hasattr(args, 'tensorboard'):
        args.tensorboard = True
    if not hasattr(args, 'save_interval'):
        args.save_interval = 10
    if not hasattr(args, 'debug'):
        args.debug = False
    if not hasattr(args, 'resume'):
        args.resume = None

    return args


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(meta_learner, meta_optimizer, train_loader, epoch, args, writer=None):
    """
    Train for one epoch using bilevel optimization

    Args:
        meta_learner: LayerWiseMetaLearner instance
        meta_optimizer: Optimizer for meta-parameters (layer_lrs, layer_wds)
        train_loader: DataLoader for training tasks
        epoch: Current epoch number
        args: Training arguments
        writer: TensorBoard SummaryWriter (optional)

    Returns:
        Dictionary containing epoch statistics:
            - 'query_loss': Average query loss
            - 'query_acc': Average query accuracy
            - 'meta_grad_norm': Average meta-gradient norm
    """
    meta_learner.model.train()

    # Metrics accumulation
    epoch_query_loss = 0.0
    epoch_query_acc = 0.0
    epoch_meta_grad_norm = 0.0
    num_tasks = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', ncols=100)

    for batch_idx, batch in enumerate(pbar):
        # Reset meta-gradients
        meta_optimizer.zero_grad()

        # Extract support and query sets from batch
        # Dataloader returns: batch['train'] and batch['test']
        # Shape: (batch_size, n_way*k_shot, C, H, W) or (batch_size, n_way*query_size, C, H, W)
        support_data = batch['train']  # (batch_size, 2, n_way*k_shot, C, H, W)
        query_data = batch['test']    # (batch_size, 2, n_way*query_size, C, H, W)

        # Accumulate gradients over task batch
        batch_query_loss = 0.0
        batch_query_acc = 0.0

        batch_size_actual = support_data[0].size(0)

        for task_idx in range(batch_size_actual):
            # Extract single task
            support_images = support_data[0][task_idx]  # (n_way*k_shot, C, H, W)
            support_labels = support_data[1][task_idx]  # (n_way*k_shot,)
            query_images = query_data[0][task_idx]      # (n_way*query_size, C, H, W)
            query_labels = query_data[1][task_idx]      # (n_way*query_size,)

            # Move to device
            device = next(meta_learner.model.parameters()).device
            support_images = support_images.to(device)
            support_labels = support_labels.to(device)
            query_images = query_images.to(device)
            query_labels = query_labels.to(device)

            # Inner loop: Fast adaptation on support set
            adapted_model = meta_learner.inner_loop_adapt(
                support_images,
                support_labels,
                inner_steps=args.inner_steps,
                first_order=args.first_order,
            )

            # Outer loop: Compute meta-gradients on query set
            grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
                adapted_model,
                query_images,
                query_labels,
            )

            # Accumulate gradients (task-level averaging)
            if meta_learner.layer_lrs.grad is None:
                meta_learner.layer_lrs.grad = grad_lrs / batch_size_actual
                meta_learner.layer_wds.grad = grad_wds / batch_size_actual
            else:
                meta_learner.layer_lrs.grad += grad_lrs / batch_size_actual
                meta_learner.layer_wds.grad += grad_wds / batch_size_actual

            # Record query set performance (for monitoring)
            with torch.no_grad():
                query_logits = adapted_model(query_images)
                query_loss = F.cross_entropy(query_logits, query_labels)
                query_acc_value, _ = compute_accuracy(query_logits, query_labels)

                batch_query_loss += query_loss.item()
                batch_query_acc += query_acc_value

            num_tasks += 1

        # Gradient clipping (prevent meta-gradient explosion)
        total_norm = torch.nn.utils.clip_grad_norm_(
            [meta_learner.layer_lrs, meta_learner.layer_wds],
            max_norm=args.grad_clip,
        )

        # Meta-optimizer step
        meta_optimizer.step()

        # Accumulate epoch statistics
        avg_query_loss = batch_query_loss / len(batch)
        avg_query_acc = batch_query_acc / len(batch)

        epoch_query_loss += avg_query_loss
        epoch_query_acc += avg_query_acc
        epoch_meta_grad_norm += total_norm.item()

        # Update progress bar
        pbar.set_postfix({
            'QLoss': f'{avg_query_loss:.4f}',
            'QAcc': f'{avg_query_acc:.4f}',
            'GradNorm': f'{total_norm.item():.4f}',
        })

        # Debug mode: print meta-gradients
        if args.debug and batch_idx % 10 == 0:
            print(f"\n[DEBUG] Batch {batch_idx}")
            print(f"  Meta-LR Gradients: {meta_learner.layer_lrs.grad.detach().cpu().numpy()}")
            print(f"  Meta-WD Gradients: {meta_learner.layer_wds.grad.detach().cpu().numpy()}")
            print(f"  Current Meta-LRs: {meta_learner.layer_lrs.detach().cpu().numpy()}")

    # Compute epoch averages
    num_batches = len(train_loader)
    stats = {
        'query_loss': epoch_query_loss / num_batches,
        'query_acc': epoch_query_acc / num_batches,
        'meta_grad_norm': epoch_meta_grad_norm / num_batches,
    }

    # TensorBoard logging
    if writer is not None:
        writer.add_scalar('Train/QueryLoss', stats['query_loss'], epoch)
        writer.add_scalar('Train/QueryAccuracy', stats['query_acc'], epoch)
        writer.add_scalar('Train/MetaGradNorm', stats['meta_grad_norm'], epoch)

        # Log layer-wise meta-parameters
        meta_params = meta_learner.get_meta_params()
        for i in range(len(meta_params['layer_lrs'])):
            writer.add_scalar(f'MetaLR/block{i+1}', meta_params['layer_lrs'][i].item(), epoch)
            writer.add_scalar(f'MetaWD/block{i+1}', meta_params['layer_wds'][i].item(), epoch)

    return stats


def validate_meta(meta_learner, val_loader, args):
    """
    Validate meta-learner on validation set

    Args:
        meta_learner: LayerWiseMetaLearner instance
        val_loader: DataLoader for validation tasks
        args: Training arguments

    Returns:
        Tuple of (mean_accuracy, confidence_interval)
    """
    meta_learner.model.eval()

    all_accuracies = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation', ncols=100):
            support_data = batch['train']
            query_data = batch['test']

            batch_size_actual = support_data[0].size(0)

            for task_idx in range(batch_size_actual):
                support_images = support_data[0][task_idx]
                support_labels = support_data[1][task_idx]
                query_images = query_data[0][task_idx]
                query_labels = query_data[1][task_idx]

                device = next(meta_learner.model.parameters()).device
                support_images = support_images.to(device)
                support_labels = support_labels.to(device)
                query_images = query_images.to(device)
                query_labels = query_labels.to(device)

                # Fast adaptation
                adapted_model = meta_learner.inner_loop_adapt(
                    support_images,
                    support_labels,
                    inner_steps=args.inner_steps,
                    first_order=True,  # Use first-order for faster validation
                )

                # Evaluate on query set
                query_logits = adapted_model(query_images)
                query_acc = compute_accuracy(query_logits, query_labels)
                all_accuracies.append(query_acc)

    # Compute mean and confidence interval
    mean_acc, ci = format_accuracy_with_ci(all_accuracies)

    return mean_acc, ci


def main():
    """Main training function"""
    args = get_args()

    # Set random seed
    set_seed(args.seed)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Initialize model
    print(f"Initializing {args.backbone} model...")
    model = ResNet12(num_classes=args.num_classes).to(device)

    # Initialize meta-learner
    print(f"Initializing meta-learner (num_layers=4)...")
    if args.global_mode:
        print(f"  Mode: Global adaptation (all layers share LR/WD)")
    else:
        print(f"  Mode: Layer-wise adaptation")
    print(f"  Learn LR: {args.learn_lr}, Learn WD: {args.learn_wd}")

    meta_learner = LayerWiseMetaLearner(
        model=model,
        num_layers=4,
        init_lr=args.inner_lr_init,
        init_wd=args.inner_wd_init,
        lr_bounds=tuple(args.lr_bounds),
        wd_bounds=tuple(args.wd_bounds),
        global_mode=args.global_mode,
        learn_lr=args.learn_lr,
        learn_wd=args.learn_wd,
    )

    # Initialize meta-optimizer (only for learnable parameters)
    learnable_params = []
    if isinstance(meta_learner.layer_lrs, nn.Parameter):
        learnable_params.append(meta_learner.layer_lrs)
        print(f"  Learnable meta-LRs: {meta_learner.layer_lrs.shape}")
    else:
        print(f"  Fixed meta-LRs: {meta_learner.layer_lrs}")

    if isinstance(meta_learner.layer_wds, nn.Parameter):
        learnable_params.append(meta_learner.layer_wds)
        print(f"  Learnable meta-WDs: {meta_learner.layer_wds.shape}")
    else:
        print(f"  Fixed meta-WDs: {meta_learner.layer_wds}")

    if not learnable_params:
        raise ValueError("No learnable meta-parameters! At least one of learn_lr or learn_wd must be True.")

    meta_optimizer = torch.optim.Adam(
        learnable_params,
        lr=args.outer_lr,
    )

    # Load checkpoint if resuming
    start_epoch = 0
    best_val_acc = 0.0

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = load_checkpoint(args.resume, model, meta_optimizer)
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('val_acc', 0.0)

        # Load meta-learner state
        if 'meta_state' in checkpoint:
            meta_learner.load_meta_state(checkpoint['meta_state'])

    # Initialize data loaders
    print(f"Loading {args.dataset} dataset...")
    train_loader = get_dataloader(
        dataset_name=args.dataset,
        data_root=args.data_root,
        split='train',
        n_way=args.n_way,
        k_shot=args.k_shot,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    val_loader = get_dataloader(
        dataset_name=args.dataset,
        data_root=args.data_root,
        split='val',
        n_way=args.n_way,
        k_shot=args.k_shot,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Initialize TensorBoard
    writer = None
    if args.tensorboard:
        log_path = os.path.join('runs', f'meta_{time.strftime("%Y%m%d_%H%M%S")}')
        writer = SummaryWriter(log_path)
        print(f"TensorBoard logs: {log_path}")

    # Training loop
    print(f"\nStarting meta-learning training...")
    print(f"Config: {args.n_way}-way {args.k_shot}-shot, {args.inner_steps} inner steps")
    print(f"Meta-LR init: {args.inner_lr_init}, Meta-WD init: {args.inner_wd_init}")
    print(f"Outer LR: {args.outer_lr}, First-order: {args.first_order}\n")

    for epoch in range(start_epoch, args.epochs):
        # Train one epoch
        train_stats = train_one_epoch(
            meta_learner, meta_optimizer, train_loader, epoch, args, writer
        )

        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Query Loss: {train_stats['query_loss']:.4f}")
        print(f"  Query Acc:  {train_stats['query_acc']:.4f}")
        print(f"  Meta Grad Norm: {train_stats['meta_grad_norm']:.4f}")

        # Print current meta-parameters
        meta_params = meta_learner.get_meta_params()
        print(f"  Meta-LRs: {meta_params['layer_lrs'].cpu().numpy()}")
        print(f"  Meta-WDs: {meta_params['layer_wds'].cpu().numpy()}")

        # Validation
        if (epoch + 1) % args.save_interval == 0:
            print(f"\nRunning validation...")
            val_acc, val_ci = validate_meta(meta_learner, val_loader, args)
            print(f"Validation Accuracy: {val_acc:.2f}% ± {val_ci:.2f}%")

            if writer is not None:
                writer.add_scalar('Val/Accuracy', val_acc, epoch)

            # Save best checkpoint
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"New best validation accuracy! Saving checkpoint...")

                save_checkpoint(
                    {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'meta_state': meta_learner.save_meta_state(),
                        'meta_optimizer': meta_optimizer.state_dict(),
                        'val_acc': val_acc,
                        'config': vars(args),
                    },
                    filepath='checkpoints/meta_best.pth',
                )

            # Save latest checkpoint
            save_checkpoint(
                {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'meta_state': meta_learner.save_meta_state(),
                    'meta_optimizer': meta_optimizer.state_dict(),
                    'val_acc': val_acc,
                    'config': vars(args),
                },
                filepath='checkpoints/meta_latest.pth',
            )

    # Training complete
    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user. Saving checkpoint...")
        # Checkpoint saving is handled in the main loop
        sys.exit(0)
