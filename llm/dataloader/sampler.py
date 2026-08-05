"""
Deterministic GPTSampler module for sequential and seeded random sample indexing.
"""

import random
from typing import Any, Iterator, Optional, Sized
import torch

try:
    from torch.utils.data import Sampler as TorchSampler
    HAS_TORCH = True
except ImportError:
    TorchSampler = object
    HAS_TORCH = False

from .exceptions import InvalidConfigError


class GPTSampler(TorchSampler):
    """
    Deterministic Sampler for auto-regressive GPT training.
    
    Responsibilities:
    - Generates sample indices for dataset iteration.
    - Supports sequential sampling (shuffle=False) and random sampling (shuffle=True).
    - Guarantees 100% deterministic sample index order when seeded (seed=42).
    - Supports set_epoch(epoch) for epoch-based reproducible shuffling across training runs.
    - Designed for future DistributedSampler extension.
    """

    def __init__(
        self,
        data_source: Sized,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
    ) -> None:
        """
        Initialize GPTSampler.
        
        Args:
            data_source: Dataset instance or Sized object with __len__.
            shuffle: Whether to shuffle indices randomly.
            seed: Integer random seed for deterministic reproducibility.
            epoch: Current training epoch index (used to mutate shuffle seed deterministically).
        """
        if data_source is None:
            raise InvalidConfigError("data_source cannot be None")

        self.data_source = data_source
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = epoch

    def set_epoch(self, epoch: int) -> None:
        """
        Set epoch index to ensure reproducible shuffling across training epochs.
        
        Args:
            epoch: Epoch index integer (e.g. 0, 1, 2, ...).
        """
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        """
        Yield sample index integers one by one.
        """
        if not self.shuffle:
            # Sequential sampling: 0, 1, 2, ..., N-1
            yield from range(self.num_samples)
        else:
            # Deterministic seeded random sampling
            g = torch.Generator()
            # Combine base seed and epoch deterministically
            g.manual_seed(self.seed + self.epoch)
            
            # Generate random permutation of indices [0, N-1]
            permuted_indices = torch.randperm(self.num_samples, generator=g).tolist()
            yield from permuted_indices

    def __len__(self) -> int:
        """Return total number of samples."""
        return self.num_samples
