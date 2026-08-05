"""
Validator module for verifying input activation tensors and dimensions for GPTLayerNorm.
"""

import torch
from .exceptions import InvalidNormalizationError


def validate_layernorm_input(x: torch.Tensor, embedding_dim: int) -> bool:
    """
    Validate input activation tensor against LayerNorm dimension bounds and data types.
    
    Args:
        x: Input activation tensor.
        embedding_dim: Expected normalized embedding dimension d_model.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidNormalizationError: If input tensor shape or dtype is invalid.
    """
    if not isinstance(x, torch.Tensor):
        raise InvalidNormalizationError("Input x must be a PyTorch torch.Tensor")

    if x.dim() < 2:
        raise InvalidNormalizationError(
            f"Input tensor must have at least 2 dimensions (batch_size, embedding_dim), got shape {tuple(x.shape)}"
        )

    if x.shape[-1] != embedding_dim:
        raise InvalidNormalizationError(
            f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({embedding_dim})"
        )

    if not torch.is_floating_point(x):
        raise InvalidNormalizationError(
            f"Input tensor must be floating point dtype (float32, float16, bfloat16), got integer/boolean dtype {x.dtype}"
        )

    return True
