"""
Domain exception hierarchy for the GPT AdamW Optimizer module.
"""


class OptimizerError(Exception):
    """Base exception for all optimizer module errors."""
    pass


class InvalidOptimizerError(OptimizerError):
    """Raised when optimizer hyperparameters or parameter groups are invalid."""
    pass


class ParameterGroupError(OptimizerError):
    """Raised when parameter group segregation fails."""
    pass
