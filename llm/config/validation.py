"""
Validation engine for verifying ModelConfig architectural parameters.
"""

from typing import TYPE_CHECKING
from .exceptions import ValidationConfigError

if TYPE_CHECKING:
    from .model_config import ModelConfig


def validate_model_config(config: "ModelConfig") -> bool:
    """
    Validate architectural parameters of a ModelConfig instance.
    
    Args:
        config: ModelConfig instance to validate.
        
    Returns:
        True if valid.
        
    Raises:
        ValidationConfigError: If any parameter check fails.
    """
    if config.vocab_size <= 0:
        raise ValidationConfigError(f"Vocabulary size must be positive, got {config.vocab_size}")

    if config.context_length <= 0:
        raise ValidationConfigError(f"Context length must be positive, got {config.context_length}")

    if config.embedding_dim <= 0:
        raise ValidationConfigError(f"Embedding dimension must be positive, got {config.embedding_dim}")

    if config.num_layers <= 0:
        raise ValidationConfigError(f"Number of layers must be positive, got {config.num_layers}")

    if config.num_heads <= 0:
        raise ValidationConfigError(f"Number of attention heads must be positive, got {config.num_heads}")

    if config.embedding_dim % config.num_heads != 0:
        raise ValidationConfigError(
            f"Embedding dimension ({config.embedding_dim}) must be divisible by attention heads ({config.num_heads})"
        )

    if not (0.0 <= config.dropout < 1.0):
        raise ValidationConfigError(f"Dropout rate must be in [0.0, 1.0), got {config.dropout}")

    if config.layer_norm_eps <= 0.0:
        raise ValidationConfigError(f"LayerNorm epsilon must be > 0.0, got {config.layer_norm_eps}")

    return True
