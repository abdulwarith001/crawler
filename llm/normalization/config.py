"""
LayerNormConfig module bridging ModelConfig to the Layer Normalization layer.
"""

from dataclasses import dataclass
from llm.config.model_config import ModelConfig
from .exceptions import InvalidNormalizationError


@dataclass
class LayerNormConfig:
    """
    Configuration options for the Layer Normalization module.
    
    Attributes:
        embedding_dim: Hidden dimension d_model over which to normalize (default: 768).
        eps: Epsilon threshold for numerical stability (default: 1e-5).
        elementwise_affine: Whether to learn scale (gamma) and shift (beta) parameters (default: True).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    embedding_dim: int = 768
    eps: float = 1e-5
    elementwise_affine: bool = True
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate normalization configuration bounds."""
        if self.embedding_dim <= 0:
            raise InvalidNormalizationError(f"embedding_dim must be > 0, got {self.embedding_dim}")
        if self.eps <= 0.0:
            raise InvalidNormalizationError(f"eps must be > 0.0, got {self.eps}")

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "LayerNormConfig":
        """
        Construct LayerNormConfig from ModelConfig instance.
        """
        return cls(
            embedding_dim=model_config.embedding_dim,
            eps=model_config.layer_norm_eps,
            elementwise_affine=model_config.bias,  # Maps bias flag to elementwise_affine
            device=model_config.device,
            dtype=model_config.dtype,
        )
