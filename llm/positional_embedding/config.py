"""
PositionalEmbeddingConfig module bridging ModelConfig to the Learned Positional Embedding layer.
"""

from dataclasses import dataclass
from llm.config.model_config import ModelConfig
from .exceptions import PositionalDimensionError


@dataclass
class PositionalEmbeddingConfig:
    """
    Configuration options for the Learned Positional Embedding module.
    
    Attributes:
        context_length: Maximum sequence context length L (default: 512).
        embedding_dim: Dense vector embedding dimension d_model (default: 768).
        initializer_range: Standard deviation range for normal distribution weights (default: 0.02).
        dropout: Embedding dropout rate float (default: 0.1).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    context_length: int = 512
    embedding_dim: int = 768
    initializer_range: float = 0.02
    dropout: float = 0.1
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate positional embedding configuration bounds."""
        if self.context_length <= 0:
            raise PositionalDimensionError(f"context_length must be > 0, got {self.context_length}")
        if self.embedding_dim <= 0:
            raise PositionalDimensionError(f"embedding_dim must be > 0, got {self.embedding_dim}")

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "PositionalEmbeddingConfig":
        """
        Construct PositionalEmbeddingConfig from ModelConfig instance.
        """
        return cls(
            context_length=model_config.context_length,
            embedding_dim=model_config.embedding_dim,
            initializer_range=model_config.initializer_range,
            dropout=model_config.dropout,
            device=model_config.device,
            dtype=model_config.dtype,
        )
