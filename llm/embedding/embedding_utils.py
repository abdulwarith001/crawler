"""
Embedding Utilities module for token ID validation and bounds checking.
"""

import torch
from .exceptions import InvalidTokenIDError


def validate_token_ids(input_ids: torch.Tensor, vocab_size: int) -> bool:
    """
    Validate input token ID tensor against vocabulary bounds and data types.
    
    Args:
        input_ids: Input token ID tensor.
        vocab_size: Vocabulary size integer bound.
        
    Returns:
    
        True if valid.
        
    Raises:
        InvalidTokenIDError: If token IDs contain negative values or exceed vocab_size.
    """
    if not isinstance(input_ids, torch.Tensor):
        raise InvalidTokenIDError("input_ids must be a PyTorch torch.Tensor")

    if input_ids.dtype not in [torch.long, torch.int32, torch.int16, torch.uint8, torch.int64]:
        raise InvalidTokenIDError(f"input_ids must have integer data type, got {input_ids.dtype}")

    if input_ids.numel() == 0:
        return True

    # Bypass .item() CPU sync during torch.compile graph tracing to avoid graph breaks
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return True

    min_id = int(input_ids.min().item())
    max_id = int(input_ids.max().item())

    if min_id < 0:
        raise InvalidTokenIDError(f"Found invalid negative token ID: {min_id}. Token IDs must be >= 0.")

    if max_id >= vocab_size:
        raise InvalidTokenIDError(
            f"Found token ID {max_id} exceeding vocabulary size limit ({vocab_size}). Token IDs must be < {vocab_size}."
        )

    return True
