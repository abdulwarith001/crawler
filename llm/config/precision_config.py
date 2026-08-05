"""
PrecisionConfig module for precision dtypes (FP32, FP16, BF16) and Automatic Mixed Precision.
"""

from dataclasses import dataclass
import torch
from .exceptions import InvalidModelConfigError


@dataclass
class PrecisionConfig:
    """
    Configuration manager for floating point numerical precision modes.
    
    Attributes:
        precision: Precision string ('float32', 'fp32', 'float16', 'fp16', 'bfloat16', 'bf16') (default: 'float32').
    """
    precision: str = "float32"

    def __post_init__(self) -> None:
        """Resolve precision mode and torch dtype."""
        p_lower = self.precision.lower()

        if p_lower in ["float32", "fp32"]:
            self.mode = "fp32"
            self.torch_dtype = torch.float32
            self.use_amp = False
            self.bytes_per_param = 4
        elif p_lower in ["float16", "fp16"]:
            self.mode = "fp16"
            self.torch_dtype = torch.float16
            self.use_amp = True
            self.bytes_per_param = 2
        elif p_lower in ["bfloat16", "bf16"]:
            self.mode = "bf16"
            self.torch_dtype = torch.bfloat16
            self.use_amp = True
            self.bytes_per_param = 2
        else:
            raise InvalidModelConfigError(f"Unsupported precision requested: '{self.precision}'")
