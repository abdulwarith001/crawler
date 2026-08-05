"""
Validator module for verifying Learning Rate Scheduler configurations and step bounds.
"""

from .config import SchedulerConfig
from .exceptions import InvalidSchedulerError


def validate_scheduler_config(config: SchedulerConfig) -> bool:
    """
    Validate scheduler configuration parameters and step bounds.
    
    Args:
        config: SchedulerConfig instance.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidSchedulerError: If scheduler configuration values are out of bounds.
    """
    if config.max_learning_rate <= 0.0:
        raise InvalidSchedulerError(f"max_learning_rate must be > 0.0, got {config.max_learning_rate}")

    if config.min_learning_rate < 0.0:
        raise InvalidSchedulerError(f"min_learning_rate must be >= 0.0, got {config.min_learning_rate}")

    if config.min_learning_rate > config.max_learning_rate:
        raise InvalidSchedulerError(
            f"min_learning_rate ({config.min_learning_rate}) cannot be greater than max_learning_rate ({config.max_learning_rate})"
        )

    if config.warmup_steps < 0:
        raise InvalidSchedulerError(f"warmup_steps must be >= 0, got {config.warmup_steps}")

    if config.total_training_steps <= 0:
        raise InvalidSchedulerError(f"total_training_steps must be > 0, got {config.total_training_steps}")

    if config.warmup_steps > config.total_training_steps:
        raise InvalidSchedulerError(
            f"warmup_steps ({config.warmup_steps}) cannot exceed total_training_steps ({config.total_training_steps})"
        )

    return True
