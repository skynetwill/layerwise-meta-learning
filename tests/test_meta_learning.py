"""
Unit tests for Meta-Learning components

Tests:
    - Meta-gradient computation correctness
    - Inner-outer loop independence
    - Layer-wise adaptation capability
    - Checkpoint save/load functionality
    - Boundary constraints
    - First-order approximation
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import tempfile
import os

from models.backbone import ResNet12
from models.meta_gradient import LayerWiseMetaLearner


@pytest.fixture
def device():
    """Get device (CPU or CUDA)"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def dummy_model(device):
    """Create a small ResNet12 model for testing"""
    model = ResNet12(num_classes=5)
    model.to(device)
    model.eval()  # Set to eval mode to disable dropout/batchnorm randomness
    return model


@pytest.fixture
def meta_learner(dummy_model):
    """Create a LayerWiseMetaLearner instance"""
    return LayerWiseMetaLearner(
        model=dummy_model,
        num_layers=4,
        init_lr=0.01,
        init_wd=5e-4,
        lr_bounds=(1e-5, 0.5),
        wd_bounds=(0.0, 1e-2),
    )


@pytest.fixture
def dummy_data(device):
    """Generate dummy support and query data for 5-way 5-shot"""
    support_images = torch.randn(25, 3, 84, 84, device=device)  # 5-way 5-shot
    support_labels = torch.arange(5, device=device).repeat_interleave(5)
    query_images = torch.randn(25, 3, 84, 84, device=device)  # 5 query per class
    query_labels = torch.arange(5, device=device).repeat_interleave(5)

    return {
        'support_images': support_images,
        'support_labels': support_labels,
        'query_images': query_images,
        'query_labels': query_labels,
    }


# ============================================================================
# Core Functionality Tests
# ============================================================================

def test_meta_gradient_computation(meta_learner, dummy_data):
    """Test meta-gradient computation correctness"""
    # Inner loop adaptation
    adapted_model = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
        first_order=False,
    )

    # Compute meta-gradients
    grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
        adapted_model,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )

    # Assertions
    assert grad_lrs.shape == (4,), f"Meta-LR gradient shape mismatch: {grad_lrs.shape}"
    assert grad_wds.shape == (4,), f"Meta-WD gradient shape mismatch: {grad_wds.shape}"

    # Check gradients are finite
    assert torch.isfinite(grad_lrs).all(), "Meta-LR gradients contain NaN or Inf"
    assert torch.isfinite(grad_wds).all(), "Meta-WD gradients contain NaN or Inf"

    # Check gradients are non-zero (meta-learning is working)
    assert grad_lrs.abs().sum() > 0, "Meta-LR gradients are all zero"


def test_inner_outer_loop_independence(meta_learner, dummy_data):
    """Test that inner loop does not modify original model"""
    # Save original model parameters
    original_params = [p.clone() for p in meta_learner.model.parameters()]

    # Execute inner loop
    adapted_model = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
        first_order=False,
    )

    # Check original model parameters are unchanged
    for orig, curr in zip(original_params, meta_learner.model.parameters()):
        assert torch.allclose(orig, curr, atol=1e-6), \
            "Inner loop modified original model parameters (should use temporary copy)"

    # Check adapted model is different from original
    adapted_params = list(adapted_model.parameters())
    original_params_current = list(meta_learner.model.parameters())

    param_changed = False
    for adapted, original in zip(adapted_params, original_params_current):
        if not torch.allclose(adapted, original, atol=1e-6):
            param_changed = True
            break

    assert param_changed, "Adapted model is identical to original (inner loop had no effect)"


def test_layer_wise_adaptation(meta_learner, dummy_data, device):
    """Test that layer-wise learning rates diverge during meta-learning"""
    # Simulate meta-learning over multiple tasks
    meta_optimizer = torch.optim.Adam(
        [meta_learner.layer_lrs, meta_learner.layer_wds],
        lr=0.001,
    )

    initial_lrs = meta_learner.layer_lrs.clone().detach()

    for _ in range(10):  # 10 meta-updates
        meta_optimizer.zero_grad()

        # Generate random task
        support_images = torch.randn(25, 3, 84, 84, device=device)
        support_labels = torch.arange(5, device=device).repeat_interleave(5)
        query_images = torch.randn(25, 3, 84, 84, device=device)
        query_labels = torch.arange(5, device=device).repeat_interleave(5)

        # Inner loop
        adapted_model = meta_learner.inner_loop_adapt(
            support_images, support_labels, inner_steps=5, first_order=False
        )

        # Outer loop
        grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
            adapted_model, query_images, query_labels
        )

        # Manually set gradients
        meta_learner.layer_lrs.grad = grad_lrs
        meta_learner.layer_wds.grad = grad_wds

        # Update meta-parameters
        meta_optimizer.step()

    # Check that layer-wise learning rates have diverged
    final_lrs = meta_learner.layer_lrs.detach()
    assert not torch.allclose(final_lrs, initial_lrs, atol=1e-3), \
        "Layer-wise learning rates did not change (meta-learning failed)"

    # Check that different layers have different learning rates
    lr_std = final_lrs.std().item()
    assert lr_std > 1e-4, \
        f"Layer-wise learning rates are too similar (std={lr_std:.6f}), expected divergence"


def test_meta_checkpoint_save_load(meta_learner, dummy_data):
    """Test checkpoint save and load functionality"""
    # Perform some meta-updates to change meta-parameters
    adapted_model = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
    )

    grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
        adapted_model,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )

    # Manually update meta-parameters
    with torch.no_grad():
        meta_learner.layer_lrs -= 0.001 * grad_lrs
        meta_learner.layer_wds -= 0.001 * grad_wds

    # Save meta-learner state
    original_state = meta_learner.save_meta_state()

    # Create new meta-learner and load state
    new_model = ResNet12(num_classes=5)
    new_meta_learner = LayerWiseMetaLearner(new_model, num_layers=4)
    new_meta_learner.load_meta_state(original_state)

    # Check that loaded state matches original
    assert torch.allclose(
        new_meta_learner.layer_lrs, meta_learner.layer_lrs, atol=1e-6
    ), "Loaded layer_lrs do not match original"

    assert torch.allclose(
        new_meta_learner.layer_wds, meta_learner.layer_wds, atol=1e-6
    ), "Loaded layer_wds do not match original"


# ============================================================================
# Boundary Constraint Tests
# ============================================================================

def test_lr_bounds_constraint(device):
    """Test that learning rate bounds are enforced"""
    model = ResNet12(num_classes=5).to(device)

    # Create meta-learner with extreme initial LR
    meta_learner = LayerWiseMetaLearner(
        model,
        num_layers=4,
        init_lr=100.0,  # Way above upper bound
        lr_bounds=(1e-5, 0.5),
    )

    # Get constrained learning rates
    for i in range(4):
        lr = meta_learner._get_layer_lr(i)
        assert lr <= 0.5, f"Learning rate {lr} exceeds upper bound 0.5"
        assert lr >= 1e-5, f"Learning rate {lr} below lower bound 1e-5"


def test_wd_bounds_constraint(device):
    """Test that weight decay bounds are enforced"""
    model = ResNet12(num_classes=5).to(device)

    # Create meta-learner with extreme initial WD
    meta_learner = LayerWiseMetaLearner(
        model,
        num_layers=4,
        init_wd=1.0,  # Way above upper bound
        wd_bounds=(0.0, 1e-2),
    )

    # Get constrained weight decay
    for i in range(4):
        wd = meta_learner._get_layer_wd(i)
        assert wd <= 1e-2, f"Weight decay {wd} exceeds upper bound 1e-2"
        assert wd >= 0.0, f"Weight decay {wd} below lower bound 0.0"


# ============================================================================
# First-Order Approximation Test
# ============================================================================

def test_first_order_approximation(meta_learner, dummy_data):
    """Test first-order approximation (FOMAML)"""
    # First-order inner loop should work without errors
    adapted_model = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
        first_order=True,  # Enable first-order approximation
    )

    # Meta-gradient computation should still work
    grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
        adapted_model,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )

    # Check gradients are valid
    assert torch.isfinite(grad_lrs).all(), "First-order meta-gradients contain NaN/Inf"
    assert grad_lrs.shape == (4,), "First-order meta-gradient shape mismatch"


# ============================================================================
# Error Handling Tests
# ============================================================================

def test_invalid_num_layers():
    """Test that invalid num_layers raises error"""
    model = ResNet12(num_classes=5)

    with pytest.raises(ValueError, match="num_layers must be positive"):
        LayerWiseMetaLearner(model, num_layers=0)

    with pytest.raises(ValueError, match="num_layers must be positive"):
        LayerWiseMetaLearner(model, num_layers=-1)


def test_mismatched_data_shape(meta_learner, device):
    """Test that mismatched data shapes are handled correctly"""
    # Wrong number of channels (should be 3 for RGB)
    support_images = torch.randn(25, 1, 84, 84, device=device)  # 1 channel instead of 3
    support_labels = torch.arange(5, device=device).repeat_interleave(5)

    # Should raise error during forward pass due to channel mismatch
    with pytest.raises((RuntimeError, ValueError)):
        adapted_model = meta_learner.inner_loop_adapt(
            support_images, support_labels, inner_steps=1
        )


def test_checkpoint_layer_mismatch(meta_learner):
    """Test that loading checkpoint with mismatched layers raises error"""
    # Save state with 4 layers
    state = meta_learner.save_meta_state()

    # Create new meta-learner with different num_layers
    new_model = ResNet12(num_classes=5)
    new_meta_learner = LayerWiseMetaLearner(new_model, num_layers=6)

    # Should raise error
    with pytest.raises(ValueError, match="Layer count mismatch"):
        new_meta_learner.load_meta_state(state)


# ============================================================================
# Integration Tests
# ============================================================================

def test_full_meta_learning_step(meta_learner, dummy_data):
    """Test a complete meta-learning step (inner + outer loop)"""
    # Setup meta-optimizer
    meta_optimizer = torch.optim.Adam(
        [meta_learner.layer_lrs, meta_learner.layer_wds],
        lr=0.001,
    )

    # Record initial meta-parameters
    initial_lrs = meta_learner.layer_lrs.clone().detach()

    # Execute one full meta-learning step
    meta_optimizer.zero_grad()

    # Inner loop
    adapted_model = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
    )

    # Outer loop
    grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
        adapted_model,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )

    # Set gradients
    meta_learner.layer_lrs.grad = grad_lrs
    meta_learner.layer_wds.grad = grad_wds

    # Update meta-parameters
    meta_optimizer.step()

    # Check that meta-parameters have changed
    final_lrs = meta_learner.layer_lrs.detach()
    assert not torch.allclose(final_lrs, initial_lrs, atol=1e-6), \
        "Meta-parameters did not update after optimizer step"


def test_parameter_to_layer_mapping(meta_learner):
    """Test that parameter-to-layer mapping is correct"""
    param_mapping = meta_learner.param_to_layer

    # Check that all parameters are mapped
    model_param_names = [name for name, _ in meta_learner.model.named_parameters()]
    assert len(param_mapping) == len(model_param_names), \
        "Parameter mapping incomplete"

    # Check that block1 parameters map to layer 0
    block1_params = [name for name in param_mapping if 'block1' in name]
    for name in block1_params:
        assert param_mapping[name] == 0, f"block1 parameter {name} not mapped to layer 0"

    # Check that block4 parameters map to layer 3
    block4_params = [name for name in param_mapping if 'block4' in name]
    for name in block4_params:
        assert param_mapping[name] == 3, f"block4 parameter {name} not mapped to layer 3"


# ============================================================================
# Performance Tests (Optional)
# ============================================================================

@pytest.mark.slow
def test_memory_efficiency_first_order_vs_second_order(meta_learner, dummy_data, device):
    """Test that first-order approximation uses less memory than second-order"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available, skipping memory test")

    torch.cuda.reset_peak_memory_stats(device)

    # Second-order (full MAML)
    adapted_model_2nd = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
        first_order=False,
    )
    grad_lrs_2nd, _ = meta_learner.compute_meta_gradient(
        adapted_model_2nd,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )
    memory_2nd = torch.cuda.max_memory_allocated(device)

    torch.cuda.reset_peak_memory_stats(device)

    # First-order (FOMAML)
    adapted_model_1st = meta_learner.inner_loop_adapt(
        dummy_data['support_images'],
        dummy_data['support_labels'],
        inner_steps=5,
        first_order=True,
    )
    grad_lrs_1st, _ = meta_learner.compute_meta_gradient(
        adapted_model_1st,
        dummy_data['query_images'],
        dummy_data['query_labels'],
    )
    memory_1st = torch.cuda.max_memory_allocated(device)

    # First-order should use less memory
    assert memory_1st < memory_2nd, \
        f"First-order used more memory ({memory_1st}) than second-order ({memory_2nd})"
