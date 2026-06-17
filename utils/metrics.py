"""
Metrics computation for Few-Shot Learning evaluation

Provides accuracy calculation with confidence intervals.
"""

import torch
import numpy as np
from typing import Tuple, Optional
from scipy import stats


def compute_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    confidence_level: float = 0.95
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """
    Compute classification accuracy with optional confidence interval

    Args:
        logits: Model predictions of shape (batch, num_classes) or (num_tasks, batch, num_classes)
        labels: Ground truth labels of shape (batch,) or (num_tasks, batch)
        confidence_level: Confidence level for interval (default: 0.95 for 95% CI)

    Returns:
        Tuple of (accuracy, confidence_interval)
        - accuracy: Mean accuracy as float
        - confidence_interval: (lower, upper) bounds or None if single batch

    Examples:
        >>> logits = torch.randn(100, 5)  # 100 samples, 5-way classification
        >>> labels = torch.randint(0, 5, (100,))
        >>> acc, ci = compute_accuracy(logits, labels)
        >>> print(f"Accuracy: {acc:.2%} ± {(ci[1]-ci[0])/2:.2%}")
    """
    # Handle both single batch and multi-task scenarios
    if logits.dim() == 2:
        # Single batch: (batch, num_classes)
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == labels).float().mean().item()
        return accuracy, None

    elif logits.dim() == 3:
        # Multi-task: (num_tasks, batch, num_classes)
        num_tasks = logits.size(0)
        accuracies = []

        for i in range(num_tasks):
            predictions = torch.argmax(logits[i], dim=1)
            task_accuracy = (predictions == labels[i]).float().mean().item()
            accuracies.append(task_accuracy)

        # Compute mean and confidence interval
        mean_accuracy = np.mean(accuracies)

        # Calculate 95% confidence interval using t-distribution
        if num_tasks > 1:
            std_error = stats.sem(accuracies)  # Standard error of mean
            ci_range = std_error * stats.t.ppf((1 + confidence_level) / 2, num_tasks - 1)
            ci_lower = mean_accuracy - ci_range
            ci_upper = mean_accuracy + ci_range
            return mean_accuracy, (ci_lower, ci_upper)
        else:
            return mean_accuracy, None

    else:
        raise ValueError(f"Expected logits to be 2D or 3D, got shape {logits.shape}")


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Compute cross-entropy loss

    Args:
        logits: Model predictions of shape (batch, num_classes)
        labels: Ground truth labels of shape (batch,)
        reduction: Loss reduction method ('mean', 'sum', or 'none')

    Returns:
        Loss tensor
    """
    return torch.nn.functional.cross_entropy(logits, labels, reduction=reduction)


def format_accuracy_with_ci(
    accuracy: float,
    ci: Optional[Tuple[float, float]] = None
) -> str:
    """
    Format accuracy with confidence interval for display

    Args:
        accuracy: Mean accuracy
        ci: Optional confidence interval (lower, upper)

    Returns:
        Formatted string

    Examples:
        >>> format_accuracy_with_ci(0.6234, (0.6176, 0.6292))
        'Accuracy: 62.34% ± 0.58%'
    """
    if ci is None:
        return f"Accuracy: {accuracy:.2%}"
    else:
        margin = (ci[1] - ci[0]) / 2
        return f"Accuracy: {accuracy:.2%} ± {margin:.2%}"
