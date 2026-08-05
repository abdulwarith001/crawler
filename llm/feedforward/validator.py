"""
Validator module for verifying input activation tensors, NaN/Inf values, and bounds for GPTFeedForward.
"""

import torch
from .exceptions import InvalidFeedForwardError


def validate_ffn_input(x: torch.Tensor, embedding_dim: int) -> bool:
    """
    Validate input activation tensor against FFN dimension bounds, dtypes, and NaN/Inf values.
    
    Args:
        x: Input activation tensor.
        embedding_dim: Expected normalized embedding dimension d_model.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidFeedForwardError: If input tensor shape, dtype, or contains NaN/Inf values.
    """
    if not isinstance(x, torch.Tensor):
        raise InvalidFeedForwardError("Input x must be a PyTorch torch.Tensor")

    if x.dim() < 2:
        raise InvalidFeedForwardError(
            f"Input tensor must have at least 2 dimensions (batch_size, embedding_dim), got shape {tuple(x.shape)}"
        )

    if x.shape[-1] != embedding_dim:
        raise InvalidFeedForwardError(
            f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({embedding_dim})"
        )

    if not torch.is_floating_point(x):
        raise InvalidFeedForwardError(
            f"Input tensor must be floating point dtype (float32, float16, bfloat16), got integer/boolean dtype {x.dtype}"
        )

    if torch.isnan(x).any():
        raise InvalidFeedForwardError("Input tensor contains invalid NaN values!")

    if torch.isinf(x).any():
        raise InvalidFeedForwardError("Input tensor contains invalid Inf values!")

    return True
