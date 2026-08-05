"""
LLM Model Configuration Package Initializer.
"""

from .defaults import get_preset
from .device_config import DeviceConfig, detect_hardware_accelerator
from .exceptions import (
    ConfigError,
    InvalidModelConfigError,
    SerializationError,
    ValidationConfigError,
)
from .generation_config import GenerationConfig
from .model_config import ModelConfig
from .precision_config import PrecisionConfig
from .tokenizer_config import TokenizerConfig
from .training_config import TrainingConfig
from .validation import validate_model_config

__all__ = [
    "ModelConfig",
    "TrainingConfig",
    "GenerationConfig",
    "TokenizerConfig",
    "DeviceConfig",
    "PrecisionConfig",
    "get_preset",
    "validate_model_config",
    "detect_hardware_accelerator",
    "ConfigError",
    "InvalidModelConfigError",
    "ValidationConfigError",
    "SerializationError",
]
