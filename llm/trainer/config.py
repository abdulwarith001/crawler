"""
TrainerConfig module defining hyperparameters and options for GPT training runs.
"""

from dataclasses import dataclass
from typing import Optional
from .exceptions import InvalidTrainerConfigError


@dataclass
class TrainerConfig:
    """
    Configuration options for the GPT Trainer.
    
    Attributes:
        batch_size: Per-device physical batch size integer (default: 32).
        gradient_accumulation_steps: Number of micro-batches to accumulate before step (default: 1).
        epochs: Total number of training epochs (default: 5).
        max_steps: Optional maximum step cutoff integer (default: None).
        learning_rate: Peak learning rate float (default: 3e-4).
        min_learning_rate: Floor minimum learning rate float (default: 3e-5).
        weight_decay: Decoupled weight decay coefficient float (default: 0.1).
        warmup_steps: Number of linear warmup steps integer (default: 2000).
        checkpoint_interval: Save checkpoint step interval integer (default: 1000).
        eval_interval: Run evaluation step interval integer (default: 500).
        log_interval: Print progress log step interval integer (default: 10).
        mixed_precision: Mixed precision mode ('no', 'fp16', 'bf16') (default: 'no').
        gradient_clipping: Maximum gradient 2-norm threshold float (default: 1.0).
        device: Target execution device string (default: 'auto').
        seed: Random seed integer (default: 42).
        compile_model: Whether to run PyTorch 2.x torch.compile (default: False).
        resume_checkpoint: Optional checkpoint file path string to resume training (default: None).
        output_directory: Directory path for saving checkpoints (default: 'checkpoints').
        patience: Optional early stopping patience step count (default: None).
        min_delta: Minimum loss improvement threshold for early stopping (default: 1e-4).
    """
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    epochs: int = 5
    max_steps: Optional[int] = None
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    checkpoint_interval: int = 1000
    eval_interval: int = 500
    log_interval: int = 10
    mixed_precision: str = "no"
    gradient_clipping: float = 1.0
    device: str = "auto"
    seed: int = 42
    compile_model: bool = False
    resume_checkpoint: Optional[str] = None
    weights_only: bool = False
    checkpoint_prefix: Optional[str] = None
    output_directory: str = "checkpoints"
    version: Optional[str] = None
    max_checkpoints_to_keep: int = 2
    patience: Optional[int] = None
    min_delta: float = 1e-4

    def __post_init__(self) -> None:
        """Validate configuration hyperparameter bounds."""
        if self.batch_size <= 0:
            raise InvalidTrainerConfigError(f"batch_size must be > 0, got {self.batch_size}")

        if self.gradient_accumulation_steps <= 0:
            raise InvalidTrainerConfigError(
                f"gradient_accumulation_steps must be > 0, got {self.gradient_accumulation_steps}"
            )

        if self.epochs <= 0:
            raise InvalidTrainerConfigError(f"epochs must be > 0, got {self.epochs}")

        if self.max_steps is not None and self.max_steps <= 0:
            raise InvalidTrainerConfigError(f"max_steps must be > 0, got {self.max_steps}")

        if self.learning_rate <= 0.0:
            raise InvalidTrainerConfigError(f"learning_rate must be > 0.0, got {self.learning_rate}")

        if self.min_learning_rate < 0.0:
            raise InvalidTrainerConfigError(f"min_learning_rate must be >= 0.0, got {self.min_learning_rate}")

        if self.weight_decay < 0.0:
            raise InvalidTrainerConfigError(f"weight_decay must be >= 0.0, got {self.weight_decay}")

        if self.warmup_steps < 0:
            raise InvalidTrainerConfigError(f"warmup_steps must be >= 0, got {self.warmup_steps}")

        if self.checkpoint_interval <= 0:
            raise InvalidTrainerConfigError(f"checkpoint_interval must be > 0, got {self.checkpoint_interval}")

        if self.eval_interval <= 0:
            raise InvalidTrainerConfigError(f"eval_interval must be > 0, got {self.eval_interval}")

        if self.log_interval <= 0:
            raise InvalidTrainerConfigError(f"log_interval must be > 0, got {self.log_interval}")

        if self.mixed_precision.lower() not in ["no", "fp16", "bf16"]:
            raise InvalidTrainerConfigError(
                f"Unsupported mixed_precision '{self.mixed_precision}'. Valid options: 'no', 'fp16', 'bf16'."
            )

        if self.gradient_clipping <= 0.0:
            raise InvalidTrainerConfigError(f"gradient_clipping must be > 0.0, got {self.gradient_clipping}")

    @property
    def effective_batch_size(self) -> int:
        """Calculate effective batch size considering gradient accumulation steps."""
        return self.batch_size * self.gradient_accumulation_steps
