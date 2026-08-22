"""
GPTDataLoader module wrapping PyTorch DataLoader for high-throughput batch generation.
"""

import random
from typing import Any, Iterator, Optional, Union
import numpy as np
import torch
from torch.utils.data import DataLoader as TorchDataLoader

from llm.dataset.dataset import GPTDataset
from .batch import Batch
from .collator import BatchCollator
from .config import TrainingConfig
from .sampler import GPTSampler


def seed_worker(worker_id: int) -> None:
    """
    Worker initialization function enforcing multi-process random seed isolation.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


from llm.trainer.distributed import get_rank, get_world_size, is_distributed
from .exact_sharded_sampler import ExactShardedSampler


class GPTDataLoader:
    """
    Production-grade GPTDataLoader wrapping PyTorch DataLoader.
    
    Responsibilities:
    - Combines GPTDataset, GPTSampler / ExactShardedSampler, and BatchCollator.
    - Yields Batch container objects (input_ids, labels) on each iteration step.
    - Configures background multi-process worker loading (num_workers, prefetch_factor).
    - Enables pinned memory host-to-device transfers.
    - Guarantees worker seed isolation via worker_init_fn.
    """

    def __init__(
        self,
        dataset: GPTDataset,
        config: Optional[TrainingConfig] = None,
        batch_size: Optional[int] = None,
        shuffle: Optional[bool] = None,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
        persistent_workers: Optional[bool] = None,
        prefetch_factor: Optional[int] = None,
        drop_last: Optional[bool] = None,
        seed: Optional[int] = None,
        sampler: Optional[Any] = None,
    ) -> None:
        """
        Initialize GPTDataLoader.
        
        Args:
            dataset: GPTDataset instance.
            config: Optional TrainingConfig instance.
            ... Override flags ...
            sampler: Optional explicit PyTorch Sampler instance (e.g. ExactShardedSampler).
        """
        self.dataset = dataset
        self.config = config or TrainingConfig()

        # Apply optional parameter overrides
        self.batch_size = batch_size if batch_size is not None else self.config.batch_size
        self.shuffle = shuffle if shuffle is not None else self.config.shuffle
        self.num_workers = num_workers if num_workers is not None else self.config.num_workers
        self.pin_memory = pin_memory if pin_memory is not None else self.config.pin_memory
        self.persistent_workers = (
            persistent_workers if persistent_workers is not None else self.config.persistent_workers
        )
        self.prefetch_factor = (
            prefetch_factor if prefetch_factor is not None else self.config.prefetch_factor
        )
        self.drop_last = drop_last if drop_last is not None else self.config.drop_last
        self.seed = seed if seed is not None else self.config.seed

        # Safety adjustment if num_workers == 0
        if self.num_workers == 0:
            self.persistent_workers = False
            self.prefetch_factor = None

        # 1. Initialize Sampler
        if sampler is not None:
            self.sampler = sampler
        elif is_distributed():
            self.sampler = ExactShardedSampler(
                dataset=self.dataset,
                world_size=get_world_size(),
                rank=get_rank(),
                shuffle=self.shuffle,
                seed=self.seed,
            )
        else:
            self.sampler = GPTSampler(
                data_source=self.dataset,
                shuffle=self.shuffle,
                seed=self.seed,
            )

        # 2. Initialize BatchCollator
        self.collator = BatchCollator()

        # 3. Instantiate PyTorch DataLoader
        self._dataloader = TorchDataLoader(
            dataset=self.dataset,
            batch_size=self.batch_size,
            sampler=self.sampler,
            collate_fn=self.collator,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            drop_last=self.drop_last,
            worker_init_fn=seed_worker if self.num_workers > 0 else None,
        )

    def set_epoch(self, epoch: int) -> None:
        """
        Set training epoch on the underlying sampler for reproducible shuffling.
        """
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __iter__(self) -> Iterator[Batch]:
        """
        Yield Batch container objects step by step.
        """
        for batch in self._dataloader:
            yield batch

    def __len__(self) -> int:
        """Return total number of mini-batches per epoch."""
        return len(self._dataloader)
