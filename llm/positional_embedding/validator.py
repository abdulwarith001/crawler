"""
Validator module for verifying position ID tensor bounds and parameters.
"""

import torch
from .exceptions import InvalidPositionIDError


def validate_position_ids(position_ids: torch.Tensor, context_length: int) -> bool:
    """
    Validate input position ID tensor against context length bounds and data types.
    
    Args:
        position_ids: Input position ID tensor.
        context_length: Maximum context length L bound.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidPositionIDError: If position IDs contain negative values or exceed context_length.
    """
    if not isinstance(position_ids, torch.Tensor):
        raise InvalidPositionIDError("position_ids must be a PyTorch torch.Tensor")

    if position_ids.dtype not in [torch.long, torch.int32, torch.int16, torch.uint8, torch.int64]:
        raise InvalidPositionIDError(f"position_ids must have integer data type, got {position_ids.dtype}")

    if position_ids.numel() == 0:
        return True

    # Bypass .item() CPU sync during torch.compile graph tracing to avoid graph breaks
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return True

    min_id = int(position_ids.min().item())
    max_id = int(position_ids.max().item())

    if min_id < 0:
        raise InvalidPositionIDError(f"Found invalid negative position ID: {min_id}. Position IDs must be >= 0.")

    if max_id >= context_length:
        raise InvalidPositionIDError(
            f"Found position ID {max_id} exceeding context length limit ({context_length}). Position IDs must be < {context_length}."
        )

    return True
