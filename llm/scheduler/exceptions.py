"""
Domain exception hierarchy for the GPT Learning Rate Scheduler module.
"""


class SchedulerError(Exception):
    """Base exception for all scheduler module errors."""
    pass


class InvalidSchedulerError(SchedulerError):
    """Raised when scheduler hyperparameters, strategy names, or configurations are invalid."""
    pass


class SchedulerStepError(SchedulerError):
    """Raised when scheduler step calculation fails."""
    pass
