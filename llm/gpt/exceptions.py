"""
Domain exception hierarchy for the complete GPT Language Model module.
"""


class GPTError(Exception):
    """Base exception for all GPT model errors."""
    pass


class InvalidGPTConfigError(GPTError):
    """Raised when GPT model configuration parameters are invalid."""
    pass


class WeightTyingError(GPTError):
    """Raised when weight tying between Token Embedding and LM Head fails."""
    pass
