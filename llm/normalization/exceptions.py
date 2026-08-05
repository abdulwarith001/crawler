"""
Domain exception hierarchy for the GPT Layer Normalization module.
"""


class LayerNormError(Exception):
    """Base exception for all layer normalization errors."""
    pass


class InvalidNormalizationError(LayerNormError):
    """Raised when normalization parameters or input dimensions are invalid."""
    pass
