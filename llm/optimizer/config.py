"""
OptimizerConfig module bridging TrainingConfig to the AdamW Optimizer layer.
"""

from dataclasses import dataclass
from typing import Tuple
from llm.config.training_config import TrainingConfig
from .exceptions import InvalidOptimizerError


@dataclass
class OptimizerConfig:
    """
    Configuration options for the GPT AdamW Optimizer.
    
    Attributes:
        learning_rate: Peak learning rate float (default: 3e-4).
        weight_decay: Decoupled weight decay coefficient float (default: 0.1).
        beta1: Exponential decay rate for 1st moment estimates (default: 0.9).
        beta2: Exponential decay rate for 2nd moment estimates (default: 0.95).
        eps: Epsilon for numerical stability (default: 1e-8).
        max_grad_norm: Maximum gradient norm for clipping (default: 1.0).
        amsgrad: Whether to use AMSGrad variant (default: False).
        fused: Whether to use PyTorch fused AdamW C++ kernel (default: False).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    amsgrad: bool = False
    fused: bool = False
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate optimizer configuration bounds."""
        if self.learning_rate <= 0.0:
            raise InvalidOptimizerError(f"learning_rate must be > 0.0, got {self.learning_rate}")

        if self.weight_decay < 0.0:
            raise InvalidOptimizerError(f"weight_decay must be >= 0.0, got {self.weight_decay}")

        if not (0.0 <= self.beta1 < 1.0) or not (0.0 <= self.beta2 < 1.0):
            raise InvalidOptimizerError(f"betas must be in [0.0, 1.0), got ({self.beta1}, {self.beta2})")

        if self.eps <= 0.0:
            raise InvalidOptimizerError(f"eps must be > 0.0, got {self.eps}")

        if self.max_grad_norm <= 0.0:
            raise InvalidOptimizerError(f"max_grad_norm must be > 0.0, got {self.max_grad_norm}")

    @property
    def betas(self) -> Tuple[float, float]:
        """Return tuple of (beta1, beta2)."""
        return (self.beta1, self.beta2)

    @classmethod
    def from_training_config(cls, training_config: TrainingConfig) -> "OptimizerConfig":
        """
        Construct OptimizerConfig from TrainingConfig instance.
        """
        return cls(
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            beta1=training_config.beta1,
            beta2=training_config.beta2,
            eps=training_config.eps,
            max_grad_norm=training_config.max_grad_norm,
            device=training_config.device,
        )
