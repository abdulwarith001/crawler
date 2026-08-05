"""
Domain exception hierarchy for the GPT Cross Entropy Loss module.
"""


class LossError(Exception):
    """Base exception for all loss module errors."""
    pass


class InvalidLossError(LossError):
    """Raised when loss inputs, shapes, or data types are invalid."""
    pass


class LabelShiftError(LossError):
    """Raised when label shifting between logits and targets fails."""
    pass
