"""
DeviceConfig module for hardware accelerator detection and torch.device management.
"""

from dataclasses import dataclass
from typing import Union
import torch
from .exceptions import InvalidModelConfigError


def detect_hardware_accelerator() -> str:
    """
    Detect best available hardware accelerator.
    
    Returns:
        String ('cuda', 'mps', or 'cpu').
    """
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


@dataclass
class DeviceConfig:
    """
    Configuration manager for PyTorch execution hardware devices.
    
    Attributes:
        device: Hardware device target string ('auto', 'cuda', 'mps', 'cpu', 'cuda:0') (default: 'auto').
    """
    device: str = "auto"

    def __post_init__(self) -> None:
        """Resolve and validate target device."""
        if self.device == "auto":
            self.device_type = detect_hardware_accelerator()
        else:
            dev_lower = self.device.lower()
            if "cuda" in dev_lower:
                if not torch.cuda.is_available():
                    self.device_type = "cpu"  # Fallback
                else:
                    self.device_type = "cuda"
            elif "mps" in dev_lower:
                if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                    self.device_type = "cpu"  # Fallback
                else:
                    self.device_type = "mps"
            elif "cpu" in dev_lower:
                self.device_type = "cpu"
            else:
                raise InvalidModelConfigError(f"Unsupported device requested: '{self.device}'")

    @property
    def torch_device(self) -> torch.device:
        """Return PyTorch torch.device instance."""
        return torch.device(self.device_type)

    @property
    def device_name(self) -> str:
        """Return human-readable device name."""
        if self.device_type == "cuda":
            return f"NVIDIA CUDA GPU ({torch.cuda.get_device_name(0)})"
        elif self.device_type == "mps":
            return "Apple Silicon GPU (Metal Performance Shaders)"
        else:
            return "Central Processing Unit (CPU)"
