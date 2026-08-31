"""
FeedForwardConfig module bridging ModelConfig to the Feed Forward Network layer.
"""

from dataclasses import dataclass
from typing import Optional
from llm.config.model_config import ModelConfig
from .exceptions import InvalidFeedForwardError


@dataclass
class FeedForwardConfig:
    """
    Configuration options for the Feed Forward Network (MLP) module.
    
    Attributes:
        embedding_dim: Input/output hidden dimension d_model (default: 768).
        mlp_hidden_dim: Expanded MLP hidden dimension d_mlp (default: 4 * embedding_dim = 3072, or ~8/3 * embedding_dim for SwiGLU).
        activation: Non-linear activation function name ('gelu', 'relu', 'silu', 'swish', 'swiglu') (default: 'gelu').
        dropout: Dropout probability float (default: 0.1).
        bias: Whether to include bias terms in linear projections (default: True).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    embedding_dim: int = 768
    mlp_hidden_dim: Optional[int] = None
    activation: str = "gelu"
    dropout: float = 0.1
    bias: bool = True
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate feed forward configuration bounds."""
        if self.embedding_dim <= 0:
            raise InvalidFeedForwardError(f"embedding_dim must be > 0, got {self.embedding_dim}")

        if self.mlp_hidden_dim is None or self.mlp_hidden_dim <= 0:
            self.mlp_hidden_dim = 4 * self.embedding_dim

        if not (0.0 <= self.dropout < 1.0):
            raise InvalidFeedForwardError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

    @property
    def expansion_ratio(self) -> float:
        """Return expansion ratio d_mlp / d_model (typically 4.0)."""
        return round(self.mlp_hidden_dim / self.embedding_dim, 2)

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "FeedForwardConfig":
        """
        Construct FeedForwardConfig from ModelConfig instance.
        """
        return cls(
            embedding_dim=model_config.embedding_dim,
            mlp_hidden_dim=model_config.mlp_hidden_dim,
            activation=model_config.activation,
            dropout=model_config.dropout,
            bias=model_config.bias,
            device=model_config.device,
            dtype=model_config.dtype,
        )
