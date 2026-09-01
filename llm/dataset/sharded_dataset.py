"""
ShardedGPTDataset module implementing zero-copy multi-shard streaming for large-scale pre-training (1TB / 500B tokens).
"""

import glob
import json
import math
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np

try:
    import torch
    from torch.utils.data import IterableDataset
    HAS_TORCH = True
except ImportError:
    IterableDataset = object
    HAS_TORCH = False

from .exceptions import DatasetError, DatasetFileNotFoundError, MetadataInvalidError


class ShardedGPTDataset(IterableDataset):
    """
    High-Throughput Sharded Streaming Dataset for multi-billion token pre-training.
    
    Architecture:
    - Streams over N indexed binary shards (`shard_00000.bin` to `shard_NNNNN.bin`).
    - Loads only 1 active shard in memory at a time via `np.memmap` (zero-copy, <100MB RAM).
    - Shards or strides work across distributed multi-GPU ranks (`rank`, `world_size`).
    - Serializes and restores exact streaming state for 100% deterministic training resumption.
    
    Shape Transformations:
        Yields: Tuple of (x, y) where:
            x: (context_length,) input token IDs
            y: (context_length,) next-token target IDs (shifted by 1)
    """

    def __init__(
        self,
        shard_paths: Union[str, List[str]],
        context_length: int = 4096,
        dtype: Union[str, np.dtype] = np.uint16,
        rank: int = 0,
        world_size: int = 1,
        shuffle_shards: bool = True,
        seed: int = 42,
        infinite: bool = True,
    ) -> None:
        """
        Initialize ShardedGPTDataset.
        
        Args:
            shard_paths: Directory containing .bin files, glob pattern, or list of file paths.
            context_length: Context window sequence length L (default: 4096).
            dtype: Binary token data type (np.uint16 for vocab < 65536, np.uint32 otherwise).
            rank: Global distributed process rank integer (0 to world_size - 1).
            world_size: Total distributed process count integer.
            shuffle_shards: Whether to pseudo-randomly shuffle shard ordering per epoch.
            seed: Random seed for deterministic shard shuffling.
            infinite: If True, continuously loops over shards across infinite epochs.
        """
        super().__init__()
        self.context_length = context_length
        self.dtype = np.dtype(dtype)
        self.bytes_per_token = self.dtype.itemsize
        self.rank = rank
        self.world_size = world_size
        self.shuffle_shards = shuffle_shards
        self.seed = seed
        self.infinite = infinite

        # 1. Discover and validate shard file paths
        if isinstance(shard_paths, str):
            if os.path.isdir(shard_paths):
                discovered = sorted(glob.glob(os.path.join(shard_paths, "**", "*.bin"), recursive=True))
            else:
                discovered = sorted(glob.glob(shard_paths))
            self.shard_files = discovered
        else:
            self.shard_files = list(shard_paths)

        if not self.shard_files:
            raise DatasetFileNotFoundError(f"No binary shard files found matching '{shard_paths}'")

        # 2. State tracking variables for checkpointing & resumption
        self.current_epoch: int = 0
        self.current_shard_idx: int = 0
        self.token_offset: int = 0
        self.samples_yielded: int = 0

    @property
    def total_shards(self) -> int:
        """Return total number of binary shard files."""
        return len(self.shard_files)

    def __len__(self) -> int:
        """Return estimated sequence count across available shards."""
        total_bytes = 0
        for s in self.shard_files:
            if os.path.exists(s):
                try:
                    total_bytes += os.path.getsize(s)
                except OSError:
                    pass
        total_tokens = total_bytes // max(1, self.bytes_per_token)
        seq_len = self.context_length + 1
        return max(1, total_tokens // max(1, seq_len))

    def _get_epoch_shards(self, epoch: int) -> List[str]:
        """Generate deterministically shuffled shard list for the specified epoch."""
        shards = list(self.shard_files)
        if self.shuffle_shards:
            rng = np.random.RandomState(self.seed + epoch)
            rng.shuffle(shards)
        # Filter shards for current rank (round-robin rank assignment)
        rank_shards = [s for i, s in enumerate(shards) if i % self.world_size == self.rank]
        return rank_shards

    def state_dict(self) -> Dict[str, Any]:
        """Capture exact streaming state for checkpoint serialization."""
        return {
            "epoch": self.current_epoch,
            "shard_idx": self.current_shard_idx,
            "token_offset": self.token_offset,
            "samples_yielded": self.samples_yielded,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore exact streaming state from checkpoint dict."""
        self.current_epoch = state.get("epoch", 0)
        self.current_shard_idx = state.get("shard_idx", 0)
        self.token_offset = state.get("token_offset", 0)
        self.samples_yielded = state.get("samples_yielded", 0)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Stream tokens from memory-mapped shards, yielding (x, y) batches.
        """
        step_size = self.context_length

        while True:
            epoch_shards = self._get_epoch_shards(self.current_epoch)
            if not epoch_shards:
                break

            while self.current_shard_idx < len(epoch_shards):
                shard_path = epoch_shards[self.current_shard_idx]
                file_size = os.path.getsize(shard_path)
                total_tokens = file_size // self.bytes_per_token

                # Memory-map the active shard in read-only mode
                mmap_array = np.memmap(
                    shard_path,
                    dtype=self.dtype,
                    mode="r",
                    shape=(total_tokens,),
                )

                # Iterate through tokens in the current shard
                while self.token_offset + self.context_length + 1 <= total_tokens:
                    # Slice contiguous chunk of length (context_length + 1)
                    chunk = mmap_array[self.token_offset : self.token_offset + self.context_length + 1]
                    self.token_offset += step_size

                    # Split into x (input) and y (target shifted by 1)
                    x_arr = chunk[:-1].astype(np.int64)
                    y_arr = chunk[1:].astype(np.int64)

                    x_tensor = torch.from_numpy(x_arr) if HAS_TORCH else x_arr
                    y_tensor = torch.from_numpy(y_arr) if HAS_TORCH else y_arr

                    self.samples_yielded += 1
                    yield x_tensor, y_tensor

                # Advance to next shard and reset token offset
                del mmap_array  # Cleanly close memory-map handle
                self.current_shard_idx += 1
                self.token_offset = 0

            if not self.infinite:
                break

            # Advance to next epoch and reset shard pointer
            self.current_epoch += 1
            self.current_shard_idx = 0
            self.token_offset = 0
