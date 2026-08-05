"""
Validator module for verifying input activation tensors and bounds for CausalSelfAttention.
"""

import torch
from .exceptions import InvalidAttentionError


def validate_attention_input(x: torch.Tensor, embedding_dim: int) -> bool:
    """
    Validate input activation tensor against attention dimension bounds, dtypes, and NaN/Inf values.
    
    Args:
        x: Input activation tensor.
        embedding_dim: Expected normalized embedding dimension d_model.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidAttentionError: If input tensor shape, dtype, or contains NaN/Inf values.
    """
    if not isinstance(x, torch.Tensor):
        raise InvalidAttentionError("Input x must be a PyTorch torch.Tensor")

    if x.dim() != 3:
        raise InvalidAttentionError(
            f"Input tensor x must be 3D of shape (batch_size, sequence_length, embedding_dim), got shape {tuple(x.shape)}"
        )

    if x.shape[-1] != embedding_dim:
        raise InvalidAttentionError(
            f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({embedding_dim})"
        )

    if not torch.is_floating_point(x):
        raise InvalidAttentionError(
            f"Input tensor must be floating point dtype (float32, float16, bfloat16), got integer/boolean dtype {x.dtype}"
        )

    if torch.isnan(x).any():
        raise InvalidAttentionError("Input tensor contains invalid NaN values!")

    if torch.isinf(x).any():
        raise InvalidAttentionError("Input tensor contains invalid Inf values!")

    return True
