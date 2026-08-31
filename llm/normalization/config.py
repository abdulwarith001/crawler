"""
LayerNormConfig module bridging ModelConfig to the Layer Normalization layer.
"""

from dataclasses import dataclass
from llm.config.model_config import ModelConfig
from .exceptions import InvalidNormalizationError


@dataclass
class LayerNormConfig:
    """
    Configuration options for the Normalization module.
    
    Attributes:
        embedding_dim: Hidden dimension d_model over which to normalize (default: 768).
        eps: Epsilon threshold for numerical stability (default: 1e-5).
        elementwise_affine: Whether to learn scale (gamma) and shift (beta) parameters (default: True).
        norm_type: Normalization type ('layernorm', 'rmsnorm') (default: 'layernorm').
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    embedding_dim: int = 768
    eps: float = 1e-5
    elementwise_affine: bool = True
    norm_type: str = "layernorm"
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate normalization configuration bounds."""
        if self.embedding_dim <= 0:
            raise InvalidNormalizationError(f"embedding_dim must be > 0, got {self.embedding_dim}")
        if self.eps <= 0.0:
            raise InvalidNormalizationError(f"eps must be > 0.0, got {self.eps}")
        if self.norm_type.lower() not in ["layernorm", "layer_norm", "rmsnorm", "rms_norm"]:
            raise InvalidNormalizationError(
                f"Unsupported norm_type '{self.norm_type}'. Valid options: 'layernorm', 'rmsnorm'."
            )

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "LayerNormConfig":
        """
        Construct LayerNormConfig from ModelConfig instance.
        """
        return cls(
            embedding_dim=model_config.embedding_dim,
            eps=model_config.layer_norm_eps,
            elementwise_affine=model_config.bias,  # Maps bias flag to elementwise_affine
            norm_type=getattr(model_config, "norm_type", "layernorm"),
            device=model_config.device,
            dtype=model_config.dtype,
        )
