"""
Training Configuration module defining TrainingConfig dataclass and device detection.
"""

import os
from dataclasses import dataclass
from typing import Optional
import torch

from .exceptions import InvalidConfigError


def auto_detect_device() -> str:
    """
    Auto-detect best available hardware accelerator (CUDA -> Apple MPS -> CPU).
    
    Returns:
        Device string ('cuda', 'mps', or 'cpu').
    """
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


@dataclass
class TrainingConfig:
    """
    Central Training Configuration dataclass.
    
    Shared by Dataset, DataLoader, Trainer, and GPT Model.
    
    Attributes:
        batch_size: Number of training samples per mini-batch (default: 32).
        context_length: Transformer sequence context window length L (default: 512).
        stride: Step stride between consecutive samples (default: equal to context_length).
        shuffle: Whether to shuffle training samples (default: True).
        num_workers: Number of background data loader process workers (default: 4).
        pin_memory: Pin memory for faster CPU to GPU host transfer (default: True).
        persistent_workers: Keep worker processes alive between epochs (default: True).
        prefetch_factor: Number of batches prefetched per worker process (default: 2).
        drop_last: Drop incomplete final batch if dataset size not divisible by batch_size (default: True).
        seed: Random seed integer for reproducible training (default: 42).
        device: Target execution device ('auto', 'cuda', 'mps', 'cpu') (default: 'auto').
    """
    batch_size: int = 32
    context_length: int = 512
    stride: Optional[int] = None
    shuffle: bool = True
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    drop_last: bool = True
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        """Validate configuration parameters and resolve target device."""
        if self.batch_size <= 0:
            raise InvalidConfigError(f"batch_size must be > 0, got {self.batch_size}")
        if self.context_length <= 0:
            raise InvalidConfigError(f"context_length must be > 0, got {self.context_length}")
        if self.num_workers < 0:
            raise InvalidConfigError(f"num_workers must be >= 0, got {self.num_workers}")
        if self.prefetch_factor < 1:
            raise InvalidConfigError(f"prefetch_factor must be >= 1, got {self.prefetch_factor}")

        if self.stride is None or self.stride <= 0:
            self.stride = self.context_length

        # Auto-adjust persistent_workers and pin_memory if num_workers == 0
        if self.num_workers == 0:
            self.persistent_workers = False
            self.prefetch_factor = None

        # Resolve device string
        if self.device == "auto":
            self.resolved_device = auto_detect_device()
        else:
            self.resolved_device = self.device.lower()

        # Disable pin_memory if running on CPU or MPS target (PyTorch does not support pin_memory on MPS)
        if self.resolved_device in ["cpu", "mps"]:
            self.pin_memory = False
