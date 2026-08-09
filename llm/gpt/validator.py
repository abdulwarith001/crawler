"""
Validator module for verifying input token IDs, sequence bounds, and logits for GPTModel.
"""

import torch
from .exceptions import InvalidGPTConfigError


def validate_gpt_input(
    input_ids: torch.Tensor,
    vocab_size: int,
    context_length: int,
) -> bool:
    """
    Validate input token ID tensor bounds and sequence length against model bounds.
    
    Args:
        input_ids: 2D integer tensor of token IDs.
        vocab_size: Maximum vocabulary size V.
        context_length: Maximum allowed context sequence length L.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidGPTConfigError: If input tensor shape, dtype, or token IDs out of bounds.
    """
    if not isinstance(input_ids, torch.Tensor):
        raise InvalidGPTConfigError("Input input_ids must be a PyTorch torch.Tensor")

    if input_ids.dim() != 2:
        raise InvalidGPTConfigError(
            f"Input input_ids must be a 2D tensor (batch_size, sequence_length), got shape {tuple(input_ids.shape)}"
        )

    if torch.is_floating_point(input_ids):
        raise InvalidGPTConfigError(
            f"Input input_ids must be integer token IDs, got float dtype {input_ids.dtype}"
        )

    batch_size, seq_len = input_ids.shape

    if seq_len > context_length:
        raise InvalidGPTConfigError(
            f"Sequence length ({seq_len}) exceeds configured maximum context_length ({context_length})"
        )

    # Bypass .item() CPU sync during torch.compile graph tracing to avoid graph breaks
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return True

    if (input_ids < 0).any() or (input_ids >= vocab_size).any():
        min_val = int(input_ids.min().item())
        max_val = int(input_ids.max().item())
        raise InvalidGPTConfigError(
            f"Input token IDs contain out-of-bounds indices [{min_val}, {max_val}] outside [0, {vocab_size - 1}]"
        )

    return True
