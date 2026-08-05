"""
Domain exception hierarchy for the GPT Multi-Head Causal Self-Attention module.
"""


class AttentionError(Exception):
    """Base exception for all attention module errors."""
    pass


class InvalidAttentionError(AttentionError):
    """Raised when attention input activation dimensions or mask shapes are invalid."""
    pass


class HeadDimensionError(AttentionError):
    """Raised when embedding_dim is not divisible by num_heads."""
    pass
