"""
Validator module verifying trainer dependencies, dataset availability, and output path permissions.
"""

import os
from typing import Optional
import torch.nn as nn
from torch.utils.data import DataLoader
from .config import TrainerConfig
from .exceptions import InvalidTrainerConfigError


def validate_trainer_setup(
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: Optional[DataLoader] = None,
    config: Optional[TrainerConfig] = None,
) -> bool:
    """
    Validate model, dataloaders, and configuration before starting training.
    
    Args:
        model: PyTorch GPTModel instance.
        train_dataloader: Training DataLoader instance.
        val_dataloader: Optional validation DataLoader instance.
        config: Optional TrainerConfig instance.
        
    Returns:
        True if valid.
        
    Raises:
        InvalidTrainerConfigError: If setup or dataloaders are invalid.
    """
    if not isinstance(model, nn.Module):
        raise InvalidTrainerConfigError("Model must be a PyTorch nn.Module instance")

    if not hasattr(train_dataloader, "__iter__"):
        raise InvalidTrainerConfigError("train_dataloader must be an iterable PyTorch DataLoader instance")

    if val_dataloader is not None and not hasattr(val_dataloader, "__iter__"):
        raise InvalidTrainerConfigError("val_dataloader must be an iterable PyTorch DataLoader instance")

    try:
        if hasattr(train_dataloader, "__len__") and len(train_dataloader) == 0:
            raise InvalidTrainerConfigError("train_dataloader contains 0 batches")
    except (TypeError, NotImplementedError):
        pass

    if config is not None:
        os.makedirs(config.output_directory, exist_ok=True)

    return True
