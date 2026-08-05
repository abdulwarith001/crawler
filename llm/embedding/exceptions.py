"""
Domain exception hierarchy for the GPT Token Embedding Layer.
"""


class EmbeddingError(Exception):
    """Base exception for all embedding errors."""
    pass


class InvalidTokenIDError(EmbeddingError):
    """Raised when token IDs in an input batch are out of vocabulary bounds."""
    pass


class EmbeddingDimensionError(EmbeddingError):
    """Raised when input tensor shape or dimension is invalid."""
    pass
