"""
EmbeddingConfig module bridging ModelConfig to the Token Embedding layer.
"""

from dataclasses import dataclass
from typing import Optional
from llm.config.model_config import ModelConfig
from .exceptions import EmbeddingDimensionError


@dataclass
class EmbeddingConfig:
    """
    Configuration options for the Token Embedding module.
    
    Attributes:
        vocab_size: Vocabulary size integer (default: 32000).
        embedding_dim: Dense vector embedding dimension d_model (default: 768).
        initializer_range: Standard deviation range for normal distribution weights (default: 0.02).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    vocab_size: int = 32000
    embedding_dim: int = 768
    initializer_range: float = 0.02
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate embedding configuration bounds."""
        if self.vocab_size <= 0:
            raise EmbeddingDimensionError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.embedding_dim <= 0:
            raise EmbeddingDimensionError(f"embedding_dim must be > 0, got {self.embedding_dim}")

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "EmbeddingConfig":
        """
        Construct EmbeddingConfig from ModelConfig instance.
        """
        return cls(
            vocab_size=model_config.vocab_size,
            embedding_dim=model_config.embedding_dim,
            initializer_range=model_config.initializer_range,
            device=model_config.device,
            dtype=model_config.dtype,
        )
