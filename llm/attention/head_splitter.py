"""
HeadSplitter module for reshaping 3D activation tensors into 4D multi-head attention tensors.
"""

import torch
from .exceptions import HeadDimensionError, InvalidAttentionError


class HeadSplitter:
    """
    Utility module for splitting hidden dimensions d_model into parallel attention heads h.
    
    Shape Transformations:
        Input:  (batch_size, sequence_length, embedding_dim)      e.g., torch.Size([32, 512, 768])
        Step 1: Reshape to (batch_size, sequence_length, h, d_k)  e.g., torch.Size([32, 512, 12, 64])
        Step 2: Transpose to (batch_size, h, sequence_length, d_k) e.g., torch.Size([32, 12, 512, 64])
    """

    @staticmethod
    def split(x: torch.Tensor, num_heads: int) -> torch.Tensor:
        """
        Split 3D tensor into 4D multi-head tensor (B, h, L, d_k).
        
        Args:
            x: 3D input tensor of shape (batch_size, sequence_length, embedding_dim).
            num_heads: Number of parallel attention heads h.
            
        Returns:
            4D tensor of shape (batch_size, num_heads, sequence_length, head_dim).
        """
        if not isinstance(x, torch.Tensor):
            raise InvalidAttentionError("Input x must be a PyTorch torch.Tensor")

        if x.dim() != 3:
            raise InvalidAttentionError(
                f"Input tensor x must be 3D of shape (batch_size, sequence_length, embedding_dim), got shape {tuple(x.shape)}"
            )

        batch_size, seq_len, embedding_dim = x.shape

        if num_heads <= 0:
            raise InvalidAttentionError(f"num_heads must be > 0, got {num_heads}")

        if embedding_dim % num_heads != 0:
            raise HeadDimensionError(
                f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
            )

        head_dim = embedding_dim // num_heads

        # 1. Reshape: (B, L, d_model) -> (B, L, h, d_k)
        x_reshaped = x.view(batch_size, seq_len, num_heads, head_dim)

        # 2. Transpose dimensions 1 and 2: (B, L, h, d_k) -> (B, h, L, d_k)
        return x_reshaped.transpose(1, 2)
