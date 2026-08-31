"""
LossConfig module defining options for GPT Cross Entropy Loss computation.
"""

from dataclasses import dataclass
from llm.config.model_config import ModelConfig
from .exceptions import InvalidLossError


@dataclass
class LossConfig:
    """
    Configuration options for the GPT Cross Entropy Loss layer.
    
    Attributes:
        ignore_index: Target token ID to ignore during loss computation (default: -100).
        label_smoothing: Label smoothing factor in [0.0, 1.0) (default: 0.0).
        reduction: Loss reduction mode ('mean', 'sum', 'none') (default: 'mean').
        shift_labels: Whether to perform auto-regressive next-token label shifting (default: True).
        z_loss_weight: Auxiliary logit regularization factor log^2(sum(exp(logits))) (default: 0.0).
        device: Hardware execution device string (default: 'auto').
        dtype: Numerical data type string (default: 'float32').
    """
    ignore_index: int = -100
    label_smoothing: float = 0.0
    reduction: str = "mean"
    shift_labels: bool = True
    z_loss_weight: float = 0.0
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate loss configuration bounds."""
        if not (0.0 <= self.label_smoothing < 1.0):
            raise InvalidLossError(f"label_smoothing must be in [0.0, 1.0), got {self.label_smoothing}")

        if self.z_loss_weight < 0.0:
            raise InvalidLossError(f"z_loss_weight must be >= 0.0, got {self.z_loss_weight}")

        if self.reduction.lower() not in ["mean", "sum", "none"]:
            raise InvalidLossError(
                f"Unsupported reduction mode '{self.reduction}'. Valid modes: 'mean', 'sum', 'none'."
            )

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> "LossConfig":
        """
        Construct LossConfig from ModelConfig instance.
        """
        return cls(
            ignore_index=-100,
            label_smoothing=0.0,
            reduction="mean",
            shift_labels=True,
            z_loss_weight=0.0,
            device=model_config.device,
            dtype=model_config.dtype,
        )
