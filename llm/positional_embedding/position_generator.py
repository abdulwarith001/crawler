"""
PositionGenerator module for creating position ID tensors for sequence locations [0, 1, ..., L-1].
"""

from typing import Optional
import torch
from .exceptions import PositionalDimensionError


class PositionGenerator:
    """
    Utility generator for creating sequence position index tensors.
    
    Generates 2D integer tensors of shape (batch_size, sequence_length) containing
    sequential position indices [0, 1, 2, ..., L-1] across every row.
    """

    @staticmethod
    def generate(
        batch_size: int,
        seq_len: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        """
        Generate 2D position ID tensor of shape (batch_size, seq_len).
        
        Args:
            batch_size: Batch size integer B.
            seq_len: Sequence length integer L.
            device: Optional PyTorch target device.
            dtype: Target data type (default: torch.long).
            
        Returns:
            Position ID tensor of shape (batch_size, seq_len).
        """
        if batch_size <= 0:
            raise PositionalDimensionError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise PositionalDimensionError(f"seq_len must be > 0, got {seq_len}")

        # Generate 1D positions: [0, 1, 2, ..., L-1]
        pos_1d = torch.arange(0, seq_len, dtype=dtype, device=device)

        # Expand to 2D: (1, L) -> (B, L)
        return pos_1d.unsqueeze(0).expand(batch_size, seq_len)

    @classmethod
    def from_tensor(cls, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Generate matching position ID tensor directly from an input token tensor.
        
        Args:
            input_ids: Input token tensor of shape (batch_size, sequence_length).
            
        Returns:
            Position ID tensor of shape (batch_size, sequence_length) on the same device.
        """
        if not isinstance(input_ids, torch.Tensor):
            raise PositionalDimensionError("input_ids must be a torch.Tensor")

        if input_ids.dim() != 2:
            raise PositionalDimensionError(f"input_ids must be 2D tensor, got shape {tuple(input_ids.shape)}")

        batch_size, seq_len = input_ids.shape
        return cls.generate(batch_size=batch_size, seq_len=seq_len, device=input_ids.device)
