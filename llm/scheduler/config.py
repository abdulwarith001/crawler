"""
SchedulerConfig module defining options for Learning Rate Schedulers.
"""

from dataclasses import dataclass
from llm.config.training_config import TrainingConfig
from .exceptions import InvalidSchedulerError


@dataclass
class SchedulerConfig:
    """
    Configuration options for Learning Rate Schedulers.
    
    Attributes:
        strategy: Strategy name string ('warmup_cosine', 'constant', 'polynomial') (default: 'warmup_cosine').
        max_learning_rate: Peak maximum learning rate float (default: 3e-4).
        min_learning_rate: Floor minimum learning rate float (default: 3e-5).
        warmup_steps: Number of linear warmup steps integer (default: 2000).
        total_training_steps: Total number of training steps integer (default: 100000).
        power: Exponent factor for polynomial decay float (default: 1.0).
        device: Execution device string (default: 'auto').
    """
    strategy: str = "warmup_cosine"
    max_learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 2000
    total_training_steps: int = 100000
    power: float = 1.0
    device: str = "auto"

    def __post_init__(self) -> None:
        """Validate scheduler configuration bounds."""
        if self.max_learning_rate <= 0.0:
            raise InvalidSchedulerError(f"max_learning_rate must be > 0.0, got {self.max_learning_rate}")

        if self.min_learning_rate < 0.0:
            raise InvalidSchedulerError(f"min_learning_rate must be >= 0.0, got {self.min_learning_rate}")

        if self.min_learning_rate > self.max_learning_rate:
            raise InvalidSchedulerError(
                f"min_learning_rate ({self.min_learning_rate}) cannot be greater than max_learning_rate ({self.max_learning_rate})"
            )

        if self.warmup_steps < 0:
            raise InvalidSchedulerError(f"warmup_steps must be >= 0, got {self.warmup_steps}")

        if self.total_training_steps <= 0:
            raise InvalidSchedulerError(f"total_training_steps must be > 0, got {self.total_training_steps}")

        if self.warmup_steps > self.total_training_steps:
            raise InvalidSchedulerError(
                f"warmup_steps ({self.warmup_steps}) cannot exceed total_training_steps ({self.total_training_steps})"
            )

        if self.power <= 0.0:
            raise InvalidSchedulerError(f"power must be > 0.0, got {self.power}")

    @classmethod
    def from_training_config(cls, training_config: TrainingConfig) -> "SchedulerConfig":
        """
        Construct SchedulerConfig from TrainingConfig instance.
        """
        return cls(
            strategy="warmup_cosine",
            max_learning_rate=training_config.learning_rate,
            min_learning_rate=training_config.min_learning_rate,
            warmup_steps=training_config.warmup_steps,
            total_training_steps=training_config.max_steps,
            device=training_config.device,
        )
