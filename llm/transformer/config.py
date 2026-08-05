"""
TransformerBlockConfig module bridging ModelConfig to the GPT Transformer Decoder Block.
"""

from dataclasses import dataclass
from typing import Optional
from llm.config.model_config import ModelConfig
from .exceptions import InvalidBlockError


@dataclass
class TransformerBlockConfig:
    """
    Configuration options for a single GPT Transformer Decoder Block.
    
    Attributes:
        embedding_dim: Hidden dimension d_model (default: 768).
        num_heads: Number of parallel attention heads h (default: 12).
        context_length: Maximum sequence context length L (default: 512).
        mlp_hidden_dim: Expanded MLP hidden dimension d_mlp (default: 3072).
        activation: FFN non-linear activation name (default: 'gelu').
        dropout: Attention & MLP dropout probability float (default: 0.1).
        bias: Whether to include bias terms in linear projections (default: True).
        layer_norm_eps: Epsilon for Layer Normalization (default: 1e-5).
        block_idx: Index of this transformer block within stacked model N (default: 0).
        num_layers: Total number of transformer blocks N in full GPT model (default: 12).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    embedding_dim: int = 768
    num_heads: int = 12
    context_length: int = 512
    mlp_hidden_dim: Optional[int] = None
    activation: str = "gelu"
    dropout: float = 0.1
    bias: bool = True
    layer_norm_eps: float = 1e-5
    block_idx: int = 0
    num_layers: int = 12
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate transformer block configuration bounds."""
        if self.embedding_dim <= 0:
            raise InvalidBlockError(f"embedding_dim must be > 0, got {self.embedding_dim}")

        if self.num_heads <= 0 or self.embedding_dim % self.num_heads != 0:
            raise InvalidBlockError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        if self.mlp_hidden_dim is None or self.mlp_hidden_dim <= 0:
            self.mlp_hidden_dim = 4 * self.embedding_dim

    @classmethod
    def from_model_config(cls, model_config: ModelConfig, block_idx: int = 0) -> "TransformerBlockConfig":
        """
        Construct TransformerBlockConfig from ModelConfig instance.
        """
        return cls(
            embedding_dim=model_config.embedding_dim,
            num_heads=model_config.num_heads,
            context_length=model_config.context_length,
            mlp_hidden_dim=model_config.mlp_hidden_dim,
            activation=model_config.activation,
            dropout=model_config.dropout,
            bias=model_config.bias,
            layer_norm_eps=model_config.layer_norm_eps,
            block_idx=block_idx,
            num_layers=model_config.num_layers,
            device=model_config.device,
            dtype=model_config.dtype,
        )
