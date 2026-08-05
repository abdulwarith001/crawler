"""
Domain exception hierarchy for the GPT Feed Forward Network (MLP) module.
"""


class FeedForwardError(Exception):
    """Base exception for all feed forward errors."""
    pass


class InvalidFeedForwardError(FeedForwardError):
    """Raised when feed forward parameters or input activation dimensions are invalid."""
    pass
