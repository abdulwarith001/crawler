"""
GPTConfig module bridging ModelConfig to the complete GPT Language Model architecture.
"""

from dataclasses import dataclass
from typing import Optional
from llm.config.model_config import ModelConfig
from .exceptions import InvalidGPTConfigError


@dataclass
class GPTConfig:
    """
    Master configuration options for the GPT Language Model architecture.
    
    Attributes:
        vocab_size: Vocabulary size V (default: 32000).
        context_length: Maximum sequence context length L (default: 512).
        embedding_dim: Hidden dimension d_model (default: 768).
        num_layers: Number of stacked GPTTransformerBlock layers N (default: 12).
        num_heads: Number of parallel attention heads h (default: 12).
        mlp_hidden_dim: Expanded MLP hidden dimension d_mlp (default: 3072).
        activation: Non-linear activation function name (default: 'gelu').
        dropout: Attention & MLP dropout probability float (default: 0.1).
        bias: Whether to include bias terms in linear projections (default: True).
        weight_tying: Whether to tie LM Head weights to Token Embedding weights (default: True).
        layer_norm_eps: Epsilon threshold for Layer Normalization (default: 1e-5).
        flash_attention: Whether to enable PyTorch 2.0 FlashAttention SDPA (default: True).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    vocab_size: int = 32000
    context_length: int = 512
    embedding_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_hidden_dim: Optional[int] = None
    activation: str = "gelu"
    dropout: float = 0.1
    bias: bool = True
    weight_tying: bool = True
    layer_norm_eps: float = 1e-5
    flash_attention: bool = True
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate GPT model configuration bounds."""
        if self.vocab_size <= 0:
            raise InvalidGPTConfigError(f"vocab_size must be > 0, got {self.vocab_size}")

        if self.context_length <= 0:
            raise InvalidGPTConfigError(f"context_length must be > 0, got {self.context_length}")

        if self.embedding_dim <= 0:
            raise InvalidGPTConfigError(f"embedding_dim must be > 0, got {self.embedding_dim}")

        if self.num_layers <= 0:
            raise InvalidGPTConfigError(f"num_layers must be > 0, got {self.num_layers}")

        if self.num_heads <= 0 or self.embedding_dim % self.num_heads != 0:
            raise InvalidGPTConfigError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        if self.mlp_hidden_dim is None or self.mlp_hidden_dim <= 0:
            self.mlp_hidden_dim = 4 * self.embedding_dim

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "GPTConfig":
        """
        Construct GPTConfig from ModelConfig instance.
        """
        return cls(
            vocab_size=model_config.vocab_size,
            context_length=model_config.context_length,
            embedding_dim=model_config.embedding_dim,
            num_layers=model_config.num_layers,
            num_heads=model_config.num_heads,
            mlp_hidden_dim=model_config.mlp_hidden_dim,
            activation=model_config.activation,
            dropout=model_config.dropout,
            bias=model_config.bias,
            weight_tying=model_config.tie_embeddings,
            layer_norm_eps=model_config.layer_norm_eps,
            flash_attention=model_config.flash_attention,
            device=model_config.device,
            dtype=model_config.dtype,
        )
