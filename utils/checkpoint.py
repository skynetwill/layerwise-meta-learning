"""
Checkpoint management for training resumption

Provides save/load functionality for model checkpoints with full training state.
"""

import os
import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    save_path: str,
    config: Optional[Dict[str, Any]] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    **kwargs
) -> None:
    """
    Save training checkpoint with full state

    Args:
        model: PyTorch model
        optimizer: Optimizer instance
        epoch: Current epoch number
        best_acc: Best validation accuracy so far
        save_path: Path to save checkpoint file
        config: Optional training configuration dict
        scheduler: Optional learning rate scheduler
        **kwargs: Additional items to save

    Examples:
        >>> save_checkpoint(
        ...     model=model,
        ...     optimizer=optimizer,
        ...     epoch=10,
        ...     best_acc=0.65,
        ...     save_path='checkpoints/best.pth',
        ...     config={'lr': 0.1, 'wd': 5e-4}
        ... )
    """
    # Ensure checkpoint directory exists
    checkpoint_dir = Path(save_path).parent
    if not checkpoint_dir.exists():
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Build checkpoint dict
    checkpoint = {
        'epoch': epoch,
        'best_acc': best_acc,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'timestamp': datetime.now().isoformat(),
    }

    # Add optional components
    if config is not None:
        checkpoint['config'] = config

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    # Add random states for reproducibility
    checkpoint['random_states'] = {
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

    # Add any additional kwargs
    checkpoint.update(kwargs)

    # Save checkpoint
    try:
        torch.save(checkpoint, save_path)
        print(f"[OK] Checkpoint saved to {save_path}")
    except Exception as e:
        print(f"[FAIL] Failed to save checkpoint: {e}")
        raise


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = 'cpu',
    strict: bool = True
) -> Dict[str, Any]:
    """
    Load checkpoint and restore training state

    Args:
        checkpoint_path: Path to checkpoint file
        model: PyTorch model to load weights into
        optimizer: Optional optimizer to restore state
        scheduler: Optional scheduler to restore state
        device: Device to load checkpoint to ('cpu' or 'cuda')
        strict: Whether to strictly enforce state_dict keys match

    Returns:
        Dictionary containing checkpoint metadata (epoch, best_acc, config, etc.)

    Examples:
        >>> metadata = load_checkpoint(
        ...     'checkpoints/best.pth',
        ...     model=model,
        ...     optimizer=optimizer,
        ...     device='cuda'
        ... )
        >>> print(f"Resuming from epoch {metadata['epoch']}")
    """
    # Validate checkpoint exists
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Load checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint: {e}")

    # Restore model weights
    try:
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        print(f"[OK] Model weights loaded from epoch {checkpoint['epoch']}")
    except Exception as e:
        raise RuntimeError(f"Failed to load model state: {e}")

    # Restore optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"[OK] Optimizer state restored")
        except Exception as e:
            print(f"[WARN] Warning: Failed to restore optimizer state: {e}")

    # Restore scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"[OK] Scheduler state restored")
        except Exception as e:
            print(f"[WARN] Warning: Failed to restore scheduler state: {e}")

    # Restore random states for reproducibility
    if 'random_states' in checkpoint:
        try:
            torch.set_rng_state(checkpoint['random_states']['torch_rng_state'])
            if torch.cuda.is_available() and checkpoint['random_states']['cuda_rng_state'] is not None:
                torch.cuda.set_rng_state_all(checkpoint['random_states']['cuda_rng_state'])
            print(f"[OK] Random states restored")
        except Exception as e:
            print(f"[WARN] Warning: Failed to restore random states: {e}")

    # Return metadata
    metadata = {
        'epoch': checkpoint.get('epoch', 0),
        'best_acc': checkpoint.get('best_acc', 0.0),
        'config': checkpoint.get('config', {}),
        'timestamp': checkpoint.get('timestamp', 'unknown'),
    }

    return metadata


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the most recent checkpoint in a directory

    Args:
        checkpoint_dir: Directory containing checkpoint files

    Returns:
        Path to latest checkpoint or None if directory is empty
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    checkpoints = list(checkpoint_dir.glob('*.pth'))
    if not checkpoints:
        return None

    # Sort by modification time
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    return str(latest)
