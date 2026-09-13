"""
Unit tests for ExactShardedSampler mathematical invariants and step-level cursor resumption.
"""

import unittest
import numpy as np
from torch.utils.data import Dataset
from llm.dataloader.exact_sharded_sampler import ExactShardedSampler, verify_sharding_invariants


class TestExactShardedSampler(unittest.TestCase):
    def test_sharding_invariants_various_sizes(self):
        """Test exact coverage and 0 duplicates across world sizes 1, 2, 4, 8."""
        dataset_sizes = [17, 100, 1024, 10000, 234195]
        for size in dataset_sizes:
            verify_sharding_invariants(size, [1, 2, 4, 8])

    def test_step_level_cursor_resumption(self):
        """Test that setting local_cursor skips exactly consumed samples with zero repeats."""
        class SequenceDataset(Dataset):
            def __len__(self):
                return 100
            def __getitem__(self, idx):
                return idx

        ds = SequenceDataset()
        world_size = 2
        rank = 0
        sampler_full = ExactShardedSampler(ds, world_size=world_size, rank=rank, shuffle=True, seed=42, epoch=0)
        full_indices = list(sampler_full)

        # Consume 15 samples on rank 0
        consumed_local = 15
        sampler_resumed = ExactShardedSampler(
            ds, world_size=world_size, rank=rank, shuffle=True, seed=42, epoch=0, start_sample=consumed_local
        )
        resumed_indices = list(sampler_resumed)

        self.assertEqual(len(resumed_indices), len(full_indices) - consumed_local)
        self.assertEqual(resumed_indices, full_indices[consumed_local:])


if __name__ == "__main__":
    unittest.main()
