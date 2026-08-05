"""
CausalMask module enforcing auto-regressive next-token causality in decoder attention.
"""

from typing import Optional
import torch
from .exceptions import InvalidAttentionError


class CausalMask:
    """
    Causal Mask generator enforcing the auto-regressive contract:
    Token i can only attend to past and current tokens j <= i, never future tokens j > i.
    
    Generates lower-triangular boolean masks of shape (1, 1, seq_len, seq_len)
    broadcasting seamlessly over (batch_size, num_heads, seq_len, seq_len).
    """

    @staticmethod
    def generate(
        seq_len: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bool,
    ) -> torch.Tensor:
        """
        Generate 4D lower-triangular causal mask tensor.
        
        Args:
            seq_len: Sequence length integer L.
            device: Optional PyTorch target device.
            dtype: Output tensor data type (default: torch.bool).
            
        Returns:
            4D boolean tensor of shape (1, 1, seq_len, seq_len) where True=allowed, False=masked.
        """
        if seq_len <= 0:
            raise InvalidAttentionError(f"seq_len must be > 0, got {seq_len}")

        # 1. Create lower-triangular 2D matrix (L, L)
        # tril matrix: 1s at and below diagonal, 0s above diagonal
        mask_2d = torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device))

        # 2. Reshape to 4D for multi-head broadcasting: (L, L) -> (1, 1, L, L)
        return mask_2d.unsqueeze(0).unsqueeze(0)
