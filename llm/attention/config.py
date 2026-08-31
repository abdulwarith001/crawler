"""
AttentionConfig module bridging ModelConfig to the Multi-Head Causal Self-Attention layer.
"""

from dataclasses import dataclass
from typing import Optional
from llm.config.model_config import ModelConfig
from .exceptions import HeadDimensionError, InvalidAttentionError


@dataclass
class AttentionConfig:
    """
    Configuration options for the Multi-Head Causal Self-Attention module.
    
    Attributes:
        embedding_dim: Hidden dimension d_model (default: 768).
        num_heads: Number of parallel attention query heads h (default: 12).
        num_kv_heads: Number of Key/Value heads for Grouped-Query Attention (default: None -> equal to num_heads).
        context_length: Maximum sequence context length L (default: 512).
        dropout: Attention matrix & output dropout rate float (default: 0.1).
        bias: Whether to include bias terms in Q, K, V & output linear projections (default: True).
        fused_qkv: Whether to use a single fused Linear(d -> 3d) for Q, K, V (default: True, auto-disabled if GQA).
        use_flash_attention: Whether to enable PyTorch 2.0 SDPA / FlashAttention (default: True).
        rotary_embeddings: Whether to enable Rotary Positional Embeddings (RoPE) (default: False).
        rope_theta: Base frequency for RoPE (default: 1,000,000.0).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    embedding_dim: int = 768
    num_heads: int = 12
    num_kv_heads: Optional[int] = None
    context_length: int = 512
    dropout: float = 0.1
    bias: bool = True
    fused_qkv: bool = True
    use_flash_attention: bool = True
    rotary_embeddings: bool = False
    rope_theta: float = 1000000.0
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate attention configuration bounds and head divisibility."""
        if self.embedding_dim <= 0:
            raise InvalidAttentionError(f"embedding_dim must be > 0, got {self.embedding_dim}")

        if self.num_heads <= 0:
            raise InvalidAttentionError(f"num_heads must be > 0, got {self.num_heads}")

        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads

        if self.num_kv_heads <= 0:
            raise InvalidAttentionError(f"num_kv_heads must be > 0, got {self.num_kv_heads}")

        if self.num_heads % self.num_kv_heads != 0:
            raise InvalidAttentionError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

        if self.context_length <= 0:
            raise InvalidAttentionError(f"context_length must be > 0, got {self.context_length}")

        if self.embedding_dim % self.num_heads != 0:
            raise HeadDimensionError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        if not (0.0 <= self.dropout < 1.0):
            raise InvalidAttentionError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

        if self.num_kv_heads != self.num_heads:
            self.fused_qkv = False

    @property
    def head_dim(self) -> int:
        """Return individual attention head dimension d_k = embedding_dim / num_heads."""
        return self.embedding_dim // self.num_heads

    @property
    def is_gqa(self) -> bool:
        """Return whether Grouped-Query Attention is active."""
        return self.num_kv_heads < self.num_heads

    @property
    def num_queries_per_kv(self) -> int:
        """Return number of query heads that share a single Key/Value head."""
        return self.num_heads // self.num_kv_heads

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "AttentionConfig":
        """
        Construct AttentionConfig from ModelConfig instance.
        """
        return cls(
            embedding_dim=model_config.embedding_dim,
            num_heads=model_config.num_heads,
            num_kv_heads=getattr(model_config, "num_kv_heads", None) or model_config.num_heads,
            context_length=model_config.context_length,
            dropout=model_config.dropout,
            bias=model_config.bias,
            fused_qkv=True,
            use_flash_attention=model_config.flash_attention,
            rotary_embeddings=getattr(model_config, "rotary_embeddings", False),
            rope_theta=getattr(model_config, "rope_theta", 1000000.0),
            device=model_config.device,
            dtype=model_config.dtype,
        )
