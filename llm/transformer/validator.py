"""
Validator module for verifying input activation tensors and bounds for GPTTransformerBlock.
"""

import torch
from .exceptions import InvalidBlockError


def validate_block_input(x: torch.Tensor, embedding_dim: int) -> bool:
    """
    Validate input activation tensor against Transformer Block dimension bounds, dtypes, and NaN/Inf values.
    
    Args:
        x: Input activation tensor.
        embedding_dim: Expected normalized embedding dimension d_model.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidBlockError: If input tensor shape, dtype, or contains NaN/Inf values.
    """
    if not isinstance(x, torch.Tensor):
        raise InvalidBlockError("Input x must be a PyTorch torch.Tensor")

    if x.dim() != 3:
        raise InvalidBlockError(
            f"Input tensor x must be 3D of shape (batch_size, sequence_length, embedding_dim), got shape {tuple(x.shape)}"
        )

    if x.shape[-1] != embedding_dim:
        raise InvalidBlockError(
            f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({embedding_dim})"
        )

    if not torch.is_floating_point(x):
        raise InvalidBlockError(
            f"Input tensor must be floating point dtype (float32, float16, bfloat16), got integer/boolean dtype {x.dtype}"
        )

    if torch.isnan(x).any():
        raise InvalidBlockError("Input tensor contains invalid NaN values!")

    if torch.isinf(x).any():
        raise InvalidBlockError("Input tensor contains invalid Inf values!")

    return True
