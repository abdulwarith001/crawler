"""
LoRA (Low-Rank Adaptation) Module for Nylon Visual Instruction Tuning (Tier B).

Provides:
1. LoRALinear: Parameter-efficient adapter wrapping nn.Linear layers:
   h = W_0 x + (alpha / rank) * B A x
   where W_0 is locked, A is initialized with Gaussian, and B is initialized to 0.
2. apply_lora: Injects LoRALinear adapters into Q, K, V attention projections while freezing base weights.
3. merge_lora_weights: Fuses learned adapter deltas into base weights for zero-overhead inference.
"""

import math
from typing import List, Optional, Set
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) layer wrapping a frozen nn.Linear module.

    Forward computation:
        h = base_linear(x) + (alpha / rank) * (lora_B(lora_A(dropout(x))))

    Guarantees:
        - Exact step-0 mathematical equivalence: lora_B is initialized to 0,
          ensuring delta_W = 0 at initialization.
        - Supports dynamic weight merging into the base matrix for zero-overhead deployment.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Freeze base linear layer weights and bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Trainable low-rank projection matrices
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.merged = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Initializes A with Kaiming-uniform / Gaussian scaling and B to 0.
        This guarantees delta_W = B @ A = 0 at step 0.
        """
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies linear transformation with low-rank adaptation delta.
        """
        if self.merged:
            return self.base_layer(x)

        base_out = self.base_layer(x)
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_out + lora_out

    def merge_weights(self) -> None:
        """Merges LoRA weights into base_layer.weight for zero-overhead inference."""
        if self.merged:
            return
        device = self.base_layer.weight.device
        dtype = self.base_layer.weight.dtype
        delta_w = (self.lora_B.weight.to(device, dtype) @ self.lora_A.weight.to(device, dtype)) * self.scaling
        self.base_layer.weight.data += delta_w
        self.merged = True

    def unmerge_weights(self) -> None:
        """Unmerges LoRA weights from base_layer.weight to resume training."""
        if not self.merged:
            return
        device = self.base_layer.weight.device
        dtype = self.base_layer.weight.dtype
        delta_w = (self.lora_B.weight.to(device, dtype) @ self.lora_A.weight.to(device, dtype)) * self.scaling
        self.base_layer.weight.data -= delta_w
        self.merged = False


def apply_lora_to_model(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_names: Optional[List[str]] = None,
) -> List[LoRALinear]:
    """
    Freezes all base parameters and injects LoRALinear modules into target attention projections.

    Args:
        model: Nylon GPTModel (or any nn.Module).
        rank: Low-rank dimension r (default: 16).
        alpha: Scaling constant alpha (default: 32.0).
        dropout: LoRA input dropout (default: 0.05).
        target_names: Module name substrings to adapt (default: ["c_attn", "q_proj", "v_proj"]).

    Returns:
        List of injected LoRALinear instances.
    """
    if target_names is None:
        target_names = ["c_attn", "q_proj", "v_proj"]

    # 1. Freeze 100% of base model parameters
    for param in model.parameters():
        param.requires_grad = False

    injected_adapters: List[LoRALinear] = []

    # 2. Recursive replacement of target modules
    def _replace_modules(parent: nn.Module) -> None:
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear) and any(t in name for t in target_names):
                adapter = LoRALinear(
                    base_layer=child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                ).to(device=child.weight.device, dtype=child.weight.dtype)
                setattr(parent, name, adapter)
                injected_adapters.append(adapter)
            else:
                _replace_modules(child)

    _replace_modules(model)
    return injected_adapters


def merge_lora_weights(model: nn.Module) -> None:
    """Merges all LoRALinear adapters throughout the model."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_weights()


def unmerge_lora_weights(model: nn.Module) -> None:
    """Unmerges all LoRALinear adapters throughout the model."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge_weights()


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Retrieves all trainable LoRA adapter parameters."""
    lora_params = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_params.extend([p for p in module.parameters() if p.requires_grad])
    return lora_params
