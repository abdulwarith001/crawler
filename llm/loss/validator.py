"""
Validator module for verifying input logits, target token IDs, NaN/Inf bounds, and dtypes for loss computation.
"""

import torch
from .exceptions import InvalidLossError


def validate_loss_input(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
) -> bool:
    """
    Validate logits and targets tensor shapes, dtypes, and bounds before loss computation.
    
    Args:
        logits: Unnormalized logits tensor of shape (batch_size, sequence_length, vocab_size).
        targets: Target token ID tensor of shape (batch_size, sequence_length).
        vocab_size: Model vocabulary size V.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidLossError: If logits or targets shape/dtype/bounds are invalid or contain NaNs/Infs.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise InvalidLossError("Both logits and targets must be PyTorch torch.Tensor instances")

    if logits.dim() != 3:
        raise InvalidLossError(
            f"Logits must be a 3D tensor (batch_size, sequence_length, vocab_size), got shape {tuple(logits.shape)}"
        )

    if targets.dim() != 2:
        raise InvalidLossError(
            f"Targets must be a 2D tensor (batch_size, sequence_length), got shape {tuple(targets.shape)}"
        )

    if logits.shape[0] != targets.shape[0] or logits.shape[1] != targets.shape[1]:
        raise InvalidLossError(
            f"Batch size or sequence length mismatch: logits shape {tuple(logits.shape)} vs targets shape {tuple(targets.shape)}"
        )

    if not torch.is_floating_point(logits):
        raise InvalidLossError(f"Logits must be floating point dtype, got {logits.dtype}")

    if torch.is_floating_point(targets):
        raise InvalidLossError(f"Targets must be integer token ID dtype, got float dtype {targets.dtype}")

    if torch.isnan(logits).any():
        raise InvalidLossError("Logits tensor contains invalid NaN values!")

    if torch.isinf(logits).any():
        raise InvalidLossError("Logits tensor contains invalid Inf values!")

    return True
