"""
Domain exception hierarchy for the GPT Transformer Decoder Block module.
"""


class TransformerError(Exception):
    """Base exception for all transformer block errors."""
    pass


class InvalidBlockError(TransformerError):
    """Raised when transformer block parameters or activation dimensions are invalid."""
    pass


class ResidualMismatchError(TransformerError):
    """Raised when residual input shape does not match sublayer output shape."""
    pass
