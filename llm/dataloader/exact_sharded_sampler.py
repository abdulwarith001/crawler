"""
Exact Zero-Drop, Zero-Duplication Distributed Sharded Sampler.

Guarantees:
- Every dataset sample appears exactly once globally per epoch.
- Zero sample duplication across ranks.
- Zero silent dropping or padding of remainder samples.
- Memory-efficient uint32/int64 NumPy permutations.
- Step-level cursor resumption support.
"""

import math
from typing import Iterator, List, Optional, Set, Union
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class ExactShardedSampler(Sampler[int]):
    """
    Deterministic distributed sampler that partitions dataset indices into non-overlapping
    strided shards across distributed ranks.
    
    Mathematical Invariants:
        sum(len(shard_r) for r in 0..W-1) == len(dataset)
        union(set(shard_r) for r in 0..W-1) == set(0..len(dataset)-1)
        intersection(shard_a, shard_b) == empty set for any a != b
    """

    def __init__(
        self,
        dataset: Dataset,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
        start_sample: int = 0,
    ) -> None:
        """
        Initialize ExactShardedSampler.
        
        Args:
            dataset: Underlying PyTorch Dataset.
            world_size: Total distributed worker count (default: auto-detected or 1).
            rank: Current process rank 0..world_size-1 (default: auto-detected or 0).
            shuffle: Whether to apply deterministic pseudorandom shuffling per epoch.
            seed: Base random seed for reproducible permutations.
            epoch: Current training epoch index.
            start_sample: Number of local samples already consumed (for mid-epoch resume).
        """
        self.dataset = dataset
        self.dataset_size = len(dataset)
        self.world_size = world_size if world_size is not None else 1
        self.rank = rank if rank is not None else 0
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = epoch
        self.local_cursor = start_sample

        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(f"Invalid rank {self.rank} for world_size {self.world_size}")

        # Compute exact local shard length
        # Slices indices: rank, rank + world_size, rank + 2*world_size, ...
        self.local_length = math.ceil((self.dataset_size - self.rank) / self.world_size) if self.dataset_size > self.rank else 0

    def __len__(self) -> int:
        """Return number of samples assigned to this rank's shard."""
        return max(0, self.local_length - self.local_cursor)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic permutation seed across ranks."""
        self.epoch = epoch
        self.local_cursor = 0

    def set_cursor(self, local_samples_consumed: int) -> None:
        """Set local consumption cursor for exact mid-epoch resume."""
        self.local_cursor = min(local_samples_consumed, self.local_length)

    def __iter__(self) -> Iterator[int]:
        """
        Yield local shard of indices for the current epoch, respecting local_cursor.
        """
        if self.dataset_size == 0 or self.local_length == 0:
            return iter([])

        if self.shuffle:
            # Deterministic global permutation generated identically across all ranks
            # Uses compact int64 / uint32 numpy array to minimize memory
            dtype = np.uint32 if self.dataset_size < 4_294_967_296 else np.int64
            rng = np.random.RandomState(self.seed + self.epoch)
            global_indices = rng.permutation(self.dataset_size).astype(dtype)
        else:
            global_indices = np.arange(self.dataset_size, dtype=np.uint32 if self.dataset_size < 4_294_967_296 else np.int64)

        # Slice this rank's non-overlapping strided shard
        rank_indices = global_indices[self.rank :: self.world_size]

        # Fast-forward past already consumed samples if resuming mid-epoch
        if self.local_cursor > 0:
            rank_indices = rank_indices[self.local_cursor :]

        # Yield indices as native integers
        for idx in rank_indices:
            yield int(idx)


def verify_sharding_invariants(dataset_size: int, world_sizes: List[int]) -> None:
    """
    Exhaustive mathematical verification utility testing sharding invariants.
    """
    class DummyDataset(Dataset):
        def __init__(self, size: int):
            self.size = size
        def __len__(self):
            return self.size
        def __getitem__(self, idx):
            return idx

    dummy_ds = DummyDataset(dataset_size)

    for ws in world_sizes:
        all_shards: List[List[int]] = []
        total_samples = 0

        for r in range(ws):
            sampler = ExactShardedSampler(
                dataset=dummy_ds,
                world_size=ws,
                rank=r,
                shuffle=True,
                seed=42,
                epoch=0,
            )
            shard_indices = list(sampler)
            all_shards.append(shard_indices)
            total_samples += len(shard_indices)

        # 1. Check total count invariant
        assert total_samples == dataset_size, (
            f"[Invariant Violation] World size {ws}: sum of shard lengths ({total_samples}) != dataset size ({dataset_size})"
        )

        # 2. Check no duplicates and full coverage
        flattened = [idx for shard in all_shards for idx in shard]
        unique_indices = set(flattened)
        assert len(unique_indices) == dataset_size, (
            f"[Invariant Violation] World size {ws}: unique indices ({len(unique_indices)}) != dataset size ({dataset_size})"
        )

        # 3. Check pairwise disjointness
        for i in range(ws):
            for j in range(i + 1, ws):
                overlap = set(all_shards[i]).intersection(set(all_shards[j]))
                assert len(overlap) == 0, (
                    f"[Invariant Violation] World size {ws}: Rank {i} and Rank {j} share {len(overlap)} colliding samples!"
                )
