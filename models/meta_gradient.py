"""
Layer-wise Meta-Gradient Learning for Few-Shot Learning

This module implements a meta-learning approach where each layer of a neural network
learns its own adaptive learning rate and weight decay through bilevel optimization.

Key Components:
    - LayerWiseMetaLearner: Manages layer-specific meta-parameters (learning rates and weight decay)
    - Inner loop: Fast adaptation on support set using meta-learned hyperparameters
    - Outer loop: Meta-gradient computation on query set to update meta-parameters

Example:
    >>> model = ResNet12(num_classes=5)
    >>> meta_learner = LayerWiseMetaLearner(model, num_layers=4)
    >>> adapted_model = meta_learner.inner_loop_adapt(support_images, support_labels)
    >>> grad_lrs, grad_wds = meta_learner.compute_meta_gradient(adapted_model, query_images, query_labels)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import higher
from typing import Tuple, Dict, Optional, List


class LayerWiseMetaLearner(nn.Module):
    """
    Layer-wise Meta-Learner for Few-Shot Learning

    Learns adaptive learning rates and weight decay coefficients for each layer
    of a neural network through bilevel optimization (MAML-style meta-learning).

    Architecture:
        - Inner loop: Fast adaptation on support set (K gradient steps)
        - Outer loop: Meta-gradient computation on query set
        - Meta-parameters: layer_lrs (learning rates), layer_wds (weight decay)

    Args:
        model: Base model (e.g., ResNet12) to be adapted
        num_layers: Number of layer groups (default: 4 for ResNet12's 4 blocks)
        init_lr: Initial meta-learning rate for all layers (default: 0.01)
        init_wd: Initial weight decay for all layers (default: 5e-4)
        lr_bounds: (min_lr, max_lr) bounds for learning rate constraints (default: (1e-5, 0.5))
        wd_bounds: (min_wd, max_wd) bounds for weight decay constraints (default: (0.0, 1e-2))
        global_mode: If True, all layers share one LR/WD (global adaptation). Default: False
        learn_lr: If True, learning rate is learnable (nn.Parameter). If False, fixed value. Default: True
        learn_wd: If True, weight decay is learnable (nn.Parameter). If False, fixed value. Default: True

    Attributes:
        layer_lrs: Learning rates - nn.Parameter (if learn_lr=True) or Tensor (if learn_lr=False)
        layer_wds: Weight decay - nn.Parameter (if learn_wd=True) or Tensor (if learn_wd=False)
        param_to_layer: Dict mapping parameter names to layer indices
        global_mode: Whether using global or layer-wise adaptation
        learn_lr: Whether learning rate is learnable
        learn_wd: Whether weight decay is learnable
    """

    def __init__(
        self,
        model: nn.Module,
        num_layers: int = 4,
        init_lr: float = 0.01,
        init_wd: float = 5e-4,
        lr_bounds: Tuple[float, float] = (1e-5, 0.5),
        wd_bounds: Tuple[float, float] = (0.0, 1e-2),
        global_mode: bool = False,
        learn_lr: bool = True,
        learn_wd: bool = True,
    ):
        super().__init__()

        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.model = model
        self.num_layers = num_layers
        self.lr_bounds = lr_bounds
        self.wd_bounds = wd_bounds
        self.global_mode = global_mode
        self.learn_lr = learn_lr
        self.learn_wd = learn_wd

        # Initialize meta-parameters based on mode
        if global_mode:
            # Global mode: all layers share one learning rate
            if learn_lr:
                self.layer_lrs = nn.Parameter(torch.tensor([init_lr], dtype=torch.float32))
            else:
                self.layer_lrs = torch.tensor([init_lr], dtype=torch.float32)
                self.register_buffer('_layer_lrs_buffer', self.layer_lrs)

            if learn_wd:
                self.layer_wds = nn.Parameter(torch.tensor([init_wd], dtype=torch.float32))
            else:
                self.layer_wds = torch.tensor([init_wd], dtype=torch.float32)
                self.register_buffer('_layer_wds_buffer', self.layer_wds)
        else:
            # Layer-wise mode: each layer has its own learning rate
            if learn_lr:
                self.layer_lrs = nn.Parameter(
                    torch.full((num_layers,), init_lr, dtype=torch.float32)
                )
            else:
                self.layer_lrs = torch.full((num_layers,), init_lr, dtype=torch.float32)
                self.register_buffer('_layer_lrs_buffer', self.layer_lrs)

            if learn_wd:
                self.layer_wds = nn.Parameter(
                    torch.full((num_layers,), init_wd, dtype=torch.float32)
                )
            else:
                self.layer_wds = torch.full((num_layers,), init_wd, dtype=torch.float32)
                self.register_buffer('_layer_wds_buffer', self.layer_wds)

        # Build parameter-to-layer mapping
        self.param_to_layer = self._build_param_mapping()

    def _build_param_mapping(self) -> Dict[str, int]:
        """
        Build mapping from parameter names to layer indices

        For ResNet12:
            - block1.* -> layer 0
            - block2.* -> layer 1
            - block3.* -> layer 2
            - block4.* or fc.* -> layer 3

        Returns:
            Dictionary mapping parameter names to layer indices (0 to num_layers-1)
        """
        param_mapping = {}

        for name, param in self.model.named_parameters():
            layer_idx = self._get_layer_index_from_name(name)
            param_mapping[name] = layer_idx

        return param_mapping

    def _get_layer_index_from_name(self, param_name: str) -> int:
        """
        Determine layer index from parameter name

        Args:
            param_name: Parameter name (e.g., 'block1.conv1.weight')

        Returns:
            Layer index (0 to num_layers-1)
        """
        # Extract block number from parameter name
        if 'block1' in param_name:
            return 0
        elif 'block2' in param_name:
            return 1
        elif 'block3' in param_name:
            return 2
        elif 'block4' in param_name or 'fc' in param_name:
            return 3
        else:
            # Default to last layer for unknown parameters
            return self.num_layers - 1

    def _get_layer_lr(self, layer_idx: int) -> torch.Tensor:
        """
        Get learning rate for specified layer with boundary constraints

        Args:
            layer_idx: Layer index (0 to num_layers-1)

        Returns:
            Constrained learning rate (scalar tensor)
        """
        if self.global_mode:
            # Global mode: all layers use the same LR
            lr = self.layer_lrs[0]
        else:
            # Layer-wise mode: each layer has its own LR
            lr = self.layer_lrs[layer_idx]

        return torch.clamp(lr, self.lr_bounds[0], self.lr_bounds[1])

    def _get_layer_wd(self, layer_idx: int) -> torch.Tensor:
        """
        Get weight decay for specified layer with boundary constraints

        Args:
            layer_idx: Layer index (0 to num_layers-1)

        Returns:
            Constrained weight decay (scalar tensor)
        """
        if self.global_mode:
            # Global mode: all layers use the same WD
            wd = self.layer_wds[0]
        else:
            # Layer-wise mode: each layer has its own WD
            wd = self.layer_wds[layer_idx]

        return torch.clamp(wd, self.wd_bounds[0], self.wd_bounds[1])

    def inner_loop_adapt(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        inner_steps: int = 5,
        first_order: bool = False,
    ) -> nn.Module:
        """
        Inner loop: Fast adaptation on support set

        Performs K gradient descent steps on the support set using layer-specific
        meta-learned learning rates and weight decay. Manually clones and updates
        model parameters to maintain computation graph for meta-gradient calculation.

        Args:
            support_images: Support set images, shape (n_way * k_shot, 3, 84, 84)
            support_labels: Support set labels, shape (n_way * k_shot,)
            inner_steps: Number of gradient descent steps (default: 5)
            first_order: If True, use first-order approximation (FOMAML) to save memory (default: False)

        Returns:
            Model with adapted parameters (temporary, does not modify self.model)

        Example:
            >>> support_images = torch.randn(25, 3, 84, 84)  # 5-way 5-shot
            >>> support_labels = torch.arange(5).repeat_interleave(5)
            >>> adapted_model = meta_learner.inner_loop_adapt(support_images, support_labels, inner_steps=5)
        """
        # Clone model for adaptation (preserve computation graph)
        # Use higher library's functional model approach
        from collections import OrderedDict

        # Get initial parameters
        params = OrderedDict()
        for name, param in self.model.named_parameters():
            params[name] = param.clone()

        # Inner loop: K gradient descent steps
        for step in range(inner_steps):
            # Temporarily set model parameters to current adapted parameters
            # This is needed for forward pass
            original_params = OrderedDict()
            for name, param in self.model.named_parameters():
                original_params[name] = param.data.clone()
                param.data = params[name]

            # Forward pass
            logits = self.model(support_images)
            loss = F.cross_entropy(logits, support_labels)

            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                self.model.parameters(),
                create_graph=(not first_order),  # Retain graph for meta-gradient
                allow_unused=False,
            )

            # Restore original parameters
            for name, param in self.model.named_parameters():
                param.data = original_params[name]

            # Apply layer-specific updates
            param_names = list(params.keys())
            for idx, (name, grad) in enumerate(zip(param_names, grads)):
                # Get layer index
                layer_idx = self.param_to_layer.get(name, self.num_layers - 1)

                # Get layer-specific hyperparameters
                layer_lr = self._get_layer_lr(layer_idx)
                layer_wd = self._get_layer_wd(layer_idx)

                # Gradient descent with L2 regularization
                # param' = param - lr * (grad + wd * param)
                params[name] = params[name] - layer_lr * (grad + layer_wd * params[name])

        # Create adapted model by temporarily overriding parameters
        # This returns a wrapper that uses adapted parameters for forward pass
        adapted_model = AdaptedModel(self.model, params)

        return adapted_model


    def compute_meta_gradient(
        self,
        adapted_model: nn.Module,
        query_images: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Outer loop: Compute meta-gradients on query set

        Computes gradients of the query loss with respect to meta-parameters
        (layer_lrs and layer_wds). These gradients are used to update the
        meta-parameters via the meta-optimizer.

        Args:
            adapted_model: Model adapted on support set (from inner_loop_adapt)
            query_images: Query set images, shape (n_way * query_size, 3, 84, 84)
            query_labels: Query set labels, shape (n_way * query_size,)

        Returns:
            Tuple of (grad_lrs, grad_wds):
                - grad_lrs: Gradient of query loss w.r.t. layer_lrs, shape (num_layers,)
                - grad_wds: Gradient of query loss w.r.t. layer_wds, shape (num_layers,)

        Example:
            >>> query_images = torch.randn(75, 3, 84, 84)  # 5-way 15-query
            >>> query_labels = torch.arange(5).repeat_interleave(15)
            >>> grad_lrs, grad_wds = meta_learner.compute_meta_gradient(adapted_model, query_images, query_labels)
        """
        # Forward pass on query set using adapted model
        logits = adapted_model(query_images)
        query_loss = F.cross_entropy(logits, query_labels)

        # Compute meta-gradients
        meta_grads = torch.autograd.grad(
            query_loss,
            [self.layer_lrs, self.layer_wds],
            retain_graph=False,  # No need to retain graph after this
        )

        grad_lrs, grad_wds = meta_grads

        # Sanity check: ensure gradients are finite
        assert torch.isfinite(grad_lrs).all(), "Meta-gradient for learning rates contains NaN or Inf"
        assert torch.isfinite(grad_wds).all(), "Meta-gradient for weight decay contains NaN or Inf"

        return grad_lrs, grad_wds

    def get_meta_params(self) -> Dict[str, torch.Tensor]:
        """
        Get current meta-parameters (for logging/visualization)

        Returns:
            Dictionary containing:
                - 'layer_lrs': Current learning rates per layer (num_layers,) or (1,) if global_mode
                - 'layer_wds': Current weight decay per layer (num_layers,) or (1,) if global_mode
                - 'global_mode': Whether using global adaptation
                - 'learn_lr': Whether LR is learnable
                - 'learn_wd': Whether WD is learnable
        """
        return {
            'layer_lrs': self.layer_lrs.detach().clone() if isinstance(self.layer_lrs, nn.Parameter) else self.layer_lrs.clone(),
            'layer_wds': self.layer_wds.detach().clone() if isinstance(self.layer_wds, nn.Parameter) else self.layer_wds.clone(),
            'global_mode': self.global_mode,
            'learn_lr': self.learn_lr,
            'learn_wd': self.learn_wd,
        }

    def save_meta_state(self) -> Dict[str, any]:
        """
        Save meta-learner state for checkpointing

        Returns:
            Dictionary containing meta-learner state:
                - 'layer_lrs': Learning rates (num_layers,)
                - 'layer_wds': Weight decay (num_layers,)
                - 'num_layers': Number of layers
                - 'lr_bounds': Learning rate bounds
                - 'wd_bounds': Weight decay bounds
                - 'param_to_layer': Parameter-to-layer mapping
        """
        return {
            'layer_lrs': self.layer_lrs.data.clone(),
            'layer_wds': self.layer_wds.data.clone(),
            'num_layers': self.num_layers,
            'lr_bounds': self.lr_bounds,
            'wd_bounds': self.wd_bounds,
            'param_to_layer': self.param_to_layer,
        }

    def load_meta_state(self, state: Dict[str, any]):
        """
        Load meta-learner state from checkpoint

        Args:
            state: Dictionary containing meta-learner state (from save_meta_state)

        Raises:
            ValueError: If num_layers mismatch between saved state and current model
        """
        if state['num_layers'] != self.num_layers:
            raise ValueError(
                f"Layer count mismatch: saved state has {state['num_layers']} layers, "
                f"but current model has {self.num_layers} layers"
            )

        self.layer_lrs.data = state['layer_lrs'].clone()
        self.layer_wds.data = state['layer_wds'].clone()
        self.lr_bounds = state['lr_bounds']
        self.wd_bounds = state['wd_bounds']
        self.param_to_layer = state['param_to_layer']


class AdaptedModel(nn.Module):
    """
    Wrapper around a model with adapted parameters

    Uses torch.func.functional_call to perform forward pass with custom parameters
    while preserving the computation graph for meta-gradient calculation.
    """

    def __init__(self, base_model: nn.Module, adapted_params: dict):
        super().__init__()
        self.base_model = base_model
        self.adapted_params = adapted_params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using adapted parameters via functional_call

        This preserves gradient flow from output to adapted_params.
        """
        # Use torch.func.functional_call for functional forward pass
        # This is available in PyTorch >= 2.0
        try:
            from torch.func import functional_call
        except ImportError:
            # Fallback for older PyTorch versions
            # Use context manager to temporarily override parameters
            import contextlib

            @contextlib.contextmanager
            def functional_call_fallback(model, params_dict):
                # Backup original parameters
                original_params = {}
                for name, param in model.named_parameters():
                    if name in params_dict:
                        original_params[name] = param
                        # Temporarily replace parameter (not .data to preserve grad)
                        # We need to use a hacky way to override
                        module = model
                        parts = name.split('.')
                        for part in parts[:-1]:
                            module = getattr(module, part)
                        setattr(module, parts[-1], nn.Parameter(params_dict[name]))

                yield model

                # Restore original parameters
                for name, param in original_params.items():
                    module = model
                    parts = name.split('.')
                    for part in parts[:-1]:
                        module = getattr(module, part)
                    setattr(module, parts[-1], param)

            with functional_call_fallback(self.base_model, self.adapted_params):
                output = self.base_model(x)
            return output

        # PyTorch 2.0+ path
        output = functional_call(self.base_model, self.adapted_params, (x,))
        return output

    def parameters(self):
        """Return adapted parameters"""
        return self.adapted_params.values()

    def named_parameters(self):
        """Return adapted parameters with names"""
        return self.adapted_params.items()
