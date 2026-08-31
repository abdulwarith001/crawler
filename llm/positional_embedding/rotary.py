"""
RotaryPositionalEmbedding (RoPE) module implementing relative position encodings for attention heads.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotates half the hidden dimensions of the input tensor.
    
    Transforms [x1, x2] -> [-x2, x1].
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Positional Embeddings to Query and Key tensors.
    
    Args:
        q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim).
        k: Key tensor of shape (batch_size, num_kv_heads, seq_len, head_dim).
        cos: Cosine cache tensor.
        sin: Sine cache tensor.
        position_ids: Optional position IDs tensor of shape (batch_size, seq_len).
        
    Returns:
        Tuple of (q_embedded, k_embedded) matching input shapes.
    """
    # cos, sin expected shape: (1, 1, seq_len, head_dim) or (batch_size, 1, seq_len, head_dim)
    seq_len = q.shape[2]
    if cos.shape[2] < seq_len:
        raise ValueError(f"Cosine cache length {cos.shape[2]} < sequence length {seq_len}")

    cos = cos[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
    sin = sin[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)

    # RoPE formula: x * cos + rotate_half(x) * sin
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) generator.
    
    Precomputes and caches sinusoidal frequencies:
        theta_i = 1000000^(-2(i-1)/d)
    and provides dynamic application to attention head projections.
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        theta: float = 1000000.0,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Initialize RotaryEmbedding.
        
        Args:
            dim: Dimension of individual attention head d_k.
            max_seq_len: Maximum context window sequence length to cache.
            theta: Base frequency scalar (default: 1,000,000.0 for modern long context).
            device: Target hardware device.
        """
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Inverse frequencies: 1 / (theta ^ (2i / dim)) for i in [0, 1, ..., dim/2 - 1]
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device)

    def _build_cache(self, seq_len: int, device: Optional[torch.device] = None) -> None:
        """Build or extend cos/sin frequency caches up to seq_len."""
        self.max_seq_len = max(self.max_seq_len, seq_len)
        t = torch.arange(self.max_seq_len, device=device or self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        # Concatenate for full head_dim: (seq_len, dim)
        emb = torch.cat((freqs, freqs), dim=-1)
        # Reshape to (1, 1, seq_len, dim) for broadcasting across (B, h, L, d_k)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cos and sin caches for the given sequence length.
        
        Args:
            x: Input tensor (used to infer seq_len, device, dtype).
            seq_len: Optional sequence length (inferred from x.shape[2] if None).
            
        Returns:
            Tuple of (cos, sin) tensors shaped (1, 1, seq_len, dim).
        """
        if seq_len is None:
            seq_len = x.shape[2] if x.dim() >= 3 else x.shape[-2]

        if seq_len > self.max_seq_len:
            self._build_cache(seq_len, device=x.device)

        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]
