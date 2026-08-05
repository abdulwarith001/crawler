"""
HeadMerger module combining 4D multi-head context tensors back into 3D activation tensors.
"""

import torch
from .exceptions import InvalidAttentionError


class HeadMerger:
    """
    Utility module for concatenating parallel attention heads back into unified embedding dimension d_model.
    
    Shape Transformations:
        Input:  (batch_size, num_heads, sequence_length, head_dim) e.g., torch.Size([32, 12, 512, 64])
        Step 1: Transpose to (batch_size, sequence_length, num_heads, head_dim)
        Step 2: Reshape to (batch_size, sequence_length, d_model)  e.g., torch.Size([32, 512, 768])
    """

    @staticmethod
    def merge(context: torch.Tensor) -> torch.Tensor:
        """
        Merge 4D multi-head tensor (B, h, L, d_k) into 3D tensor (B, L, d_model).
        
        Args:
            context: 4D context tensor of shape (batch_size, num_heads, sequence_length, head_dim).
            
        Returns:
            3D tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        if not isinstance(context, torch.Tensor):
            raise InvalidAttentionError("Input context must be a PyTorch torch.Tensor")

        if context.dim() != 4:
            raise InvalidAttentionError(
                f"Input context tensor must be 4D of shape (batch_size, num_heads, sequence_length, head_dim), got shape {tuple(context.shape)}"
            )

        batch_size, num_heads, seq_len, head_dim = context.shape
        embedding_dim = num_heads * head_dim

        # 1. Transpose dimensions 1 and 2: (B, h, L, d_k) -> (B, L, h, d_k)
        # 2. Reshape to contiguous 3D matrix: (B, L, h, d_k) -> (B, L, d_model)
        return context.transpose(1, 2).contiguous().view(batch_size, seq_len, embedding_dim)
