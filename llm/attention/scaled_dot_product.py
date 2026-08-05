"""
ScaledDotProductAttention module computing softmax-normalized causal attention weights over Value matrices.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn

from .causal_mask import CausalMask
from .exceptions import InvalidAttentionError


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention engine for Multi-Head Self-Attention.
    
    Mathematics:
        Attention(Q, K, V) = softmax( (Q @ K^T) / sqrt(d_k) + Mask ) @ V
        
    Shape Transformations:
        Q, K, V:    (batch_size, num_heads, sequence_length, head_dim)
        Scores:     (batch_size, num_heads, sequence_length, sequence_length)
        Context:    (batch_size, num_heads, sequence_length, head_dim)
    """

    def __init__(self, dropout: float = 0.1) -> None:
        """
        Initialize ScaledDotProductAttention module.
        
        Args:
            dropout: Attention weight dropout probability (default: 0.1).
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass computing scaled dot-product attention context vectors and weights.
        
        Args:
            query: 4D Query tensor of shape (batch_size, num_heads, seq_len, head_dim).
            key: 4D Key tensor of shape (batch_size, num_heads, seq_len, head_dim).
            value: 4D Value tensor of shape (batch_size, num_heads, seq_len, head_dim).
            mask: Optional 4D mask tensor of shape (1, 1, seq_len, seq_len) or (B, 1, L, L).
            is_causal: Whether to auto-generate lower-triangular causal mask if mask is None.
            
        Returns:
            Tuple of (context_tensor, attention_weights_tensor).
        """
        if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            raise InvalidAttentionError("Query, Key, and Value tensors must all be 4D (B, h, L, d_k)")

        batch_size, num_heads, seq_len, head_dim = query.shape

        # 1. Compute Q @ K^T: (B, h, L, d_k) @ (B, h, d_k, L) -> (B, h, L, L)
        scores = torch.matmul(query, key.transpose(-2, -1))

        # 2. Scale by 1 / sqrt(d_k) for numerical variance stability
        scale = 1.0 / math.sqrt(head_dim)
        scores = scores * scale

        # 3. Apply Causal Mask if requested or provided
        if mask is None and is_causal:
            mask = CausalMask.generate(seq_len=seq_len, device=query.device)

        if mask is not None:
            # Fill masked positions (where mask == 0 or mask == False) with -inf
            # softmax(-inf) = 0.0, completely disabling attention to future tokens!
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores.masked_fill(mask == 0, float("-inf"))

        # 4. Softmax over the final sequence dimension: (B, h, L, L) -> (B, h, L, L)
        attn_weights = torch.softmax(scores, dim=-1)

        # Handle edge case where entire row is masked (prevents NaNs)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        # 5. Apply attention dropout
        attn_weights_dropped = self.dropout(attn_weights)

        # 6. Compute Attention @ V: (B, h, L, L) @ (B, h, L, d_k) -> (B, h, L, d_k)
        context = torch.matmul(attn_weights_dropped, value)

        return context, attn_weights
