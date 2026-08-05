"""
Validator module for verifying optimizer hyperparameters and model parameter states.
"""

import torch.nn as nn
from .config import OptimizerConfig
from .exceptions import InvalidOptimizerError


def validate_optimizer_config(config: OptimizerConfig) -> bool:
    """
    Validate optimizer configuration parameters.
    
    Args:
        config: OptimizerConfig instance.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidOptimizerError: If hyperparameter values are out of bounds.
    """
    if config.learning_rate <= 0.0:
        raise InvalidOptimizerError(f"learning_rate must be > 0.0, got {config.learning_rate}")

    if config.weight_decay < 0.0:
        raise InvalidOptimizerError(f"weight_decay must be >= 0.0, got {config.weight_decay}")

    if not (0.0 <= config.beta1 < 1.0) or not (0.0 <= config.beta2 < 1.0):
        raise InvalidOptimizerError(f"betas must be in [0.0, 1.0), got ({config.beta1}, {config.beta2})")

    if config.eps <= 0.0:
        raise InvalidOptimizerError(f"eps must be > 0.0, got {config.eps}")

    if config.max_grad_norm <= 0.0:
        raise InvalidOptimizerError(f"max_grad_norm must be > 0.0, got {config.max_grad_norm}")

    return True


def validate_optimizer_state(model: nn.Module) -> bool:
    """
    Validate that target model contains valid trainable parameters.
    
    Args:
        model: PyTorch nn.Module instance.
        
    Returns:
        True if model has trainable parameters.
        
    Raises:
        InvalidOptimizerError: If model has no trainable parameters.
    """
    if not isinstance(model, nn.Module):
        raise InvalidOptimizerError("Input model must be a PyTorch nn.Module")

    trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
    if trainable_count == 0:
        raise InvalidOptimizerError("Model contains no trainable parameters with requires_grad=True")

    return True
