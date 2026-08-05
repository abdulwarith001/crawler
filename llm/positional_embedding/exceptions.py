"""
Domain exception hierarchy for the GPT Learned Positional Embedding layer.
"""


class PositionalEmbeddingError(Exception):
    """Base exception for all positional embedding errors."""
    pass


class InvalidPositionIDError(PositionalEmbeddingError):
    """Raised when position IDs in an input batch are out of context length bounds."""
    pass


class PositionalDimensionError(PositionalEmbeddingError):
    """Raised when input tensor shape or dimension is invalid."""
    pass
