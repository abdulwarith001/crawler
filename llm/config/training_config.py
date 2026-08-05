"""
TrainingConfig module defining hyper-parameters for model training & optimization.
"""

from dataclasses import dataclass
from typing import Optional
from .exceptions import InvalidModelConfigError


@dataclass
class TrainingConfig:
    """
    Configuration blueprint for GPT Model Training & Optimization loops.
    
    Attributes:
        batch_size: Per-device batch size integer (default: 32).
        learning_rate: Peak learning rate float (default: 3e-4).
        weight_decay: AdamW weight decay coefficient float (default: 0.1).
        epochs: Total number of training epochs (default: 10).
        gradient_accumulation_steps: Number of forward/backward steps before optimizer step (default: 1).
        max_grad_norm: Maximum gradient norm for gradient clipping (default: 1.0).
        optimizer: Optimizer name string ('adamw', 'adam', 'sgd') (default: 'adamw').
        scheduler: Learning rate scheduler ('cosine', 'linear', 'constant') (default: 'cosine').
        warmup_steps: Number of linear warmup steps (default: 2000).
        mixed_precision: Automatic Mixed Precision mode ('no', 'fp16', 'bf16') (default: 'fp16').
        compile_model: Whether to enable PyTorch 2.0 torch.compile() (default: False).
        checkpoint_interval: Batch steps interval between saving checkpoints (default: 1000).
        evaluation_interval: Batch steps interval between evaluation runs (default: 500).
        logging_interval: Batch steps interval between logging metrics (default: 10).
        seed: Random seed integer (default: 42).
    """
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    epochs: int = 10
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_steps: int = 2000
    mixed_precision: str = "fp16"
    compile_model: bool = False
    checkpoint_interval: int = 1000
    evaluation_interval: int = 500
    logging_interval: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate training parameters."""
        if self.batch_size <= 0:
            raise InvalidModelConfigError(f"batch_size must be > 0, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise InvalidModelConfigError(f"learning_rate must be > 0.0, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise InvalidModelConfigError(f"weight_decay must be >= 0.0, got {self.weight_decay}")
        if self.epochs <= 0:
            raise InvalidModelConfigError(f"epochs must be > 0, got {self.epochs}")
        if self.gradient_accumulation_steps <= 0:
            raise InvalidModelConfigError(f"gradient_accumulation_steps must be > 0, got {self.gradient_accumulation_steps}")
        if self.max_grad_norm < 0.0:
            raise InvalidModelConfigError(f"max_grad_norm must be >= 0.0, got {self.max_grad_norm}")

    @property
    def effective_batch_size(self) -> int:
        """Return total effective batch size (batch_size * gradient_accumulation_steps)."""
        return self.batch_size * self.gradient_accumulation_steps
