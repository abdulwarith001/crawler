"""
Domain exception hierarchy for the GPT Trainer module.
"""


class TrainerError(Exception):
    """Base exception for all trainer module errors."""
    pass


class InvalidTrainerConfigError(TrainerError):
    """Raised when trainer configuration values or hyperparameters are invalid."""
    pass


class CheckpointError(TrainerError):
    """Raised when loading, saving, or parsing checkpoint state dicts fails."""
    pass
