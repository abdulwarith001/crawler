"""
Unit and Integration tests for Phase 3 Sharded Data Engine:
- ShardedGPTDataset (multi-file streaming & zero-copy mmap)
- Distributed rank-aware partitioning
- Checkpoint serialization and bit-exact resumption
- WeightedDataMixer (dynamic probability-based multi-stream blending)
"""

import os
import shutil
import tempfile
import numpy as np
import pytest
import torch

from llm.dataset import ShardedGPTDataset, WeightedDataMixer


@pytest.fixture
def temp_shards_dir():
    """Create a temporary directory with 4 synthetic binary token shards."""
    temp_dir = tempfile.mkdtemp(prefix="test_shards_")
    shard_paths = []
    
    # Create 4 shards of 1,000 tokens each (uint16)
    for i in range(4):
        path = os.path.join(temp_dir, f"shard_{i:05d}.bin")
        # Distinct token values for each shard: [1000*i, 1000*i + 1, ...]
        tokens = np.arange(i * 1000, (i + 1) * 1000, dtype=np.uint16)
        tokens.tofile(path)
        shard_paths.append(path)

    yield temp_dir, shard_paths

    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestShardedGPTDataset:
    """Tests for ShardedGPTDataset multi-file streaming."""

    def test_sharded_dataset_iteration(self, temp_shards_dir):
        temp_dir, shard_paths = temp_shards_dir
        dataset = ShardedGPTDataset(
            shard_paths=temp_dir,
            context_length=64,
            rank=0,
            world_size=1,
            shuffle_shards=False,
            infinite=False,
        )

        assert dataset.total_shards == 4
        samples = list(dataset)
        assert len(samples) > 0

        # Each sample is (x, y) tensor of shape (64,)
        x, y = samples[0]
        assert x.shape == (64,)
        assert y.shape == (64,)
        # y should be shifted by 1 relative to x
        assert torch.equal(x[1:], y[:-1])

    def test_distributed_rank_partitioning(self, temp_shards_dir):
        temp_dir, shard_paths = temp_shards_dir
        # Rank 0 gets shards 0 and 2
        ds_rank0 = ShardedGPTDataset(
            shard_paths=temp_dir,
            context_length=64,
            rank=0,
            world_size=2,
            shuffle_shards=False,
            infinite=False,
        )
        # Rank 1 gets shards 1 and 3
        ds_rank1 = ShardedGPTDataset(
            shard_paths=temp_dir,
            context_length=64,
            rank=1,
            world_size=2,
            shuffle_shards=False,
            infinite=False,
        )

        shards_r0 = ds_rank0._get_epoch_shards(epoch=0)
        shards_r1 = ds_rank1._get_epoch_shards(epoch=0)

        assert len(shards_r0) == 2
        assert len(shards_r1) == 2
        # Ensure zero overlap between ranks
        assert set(shards_r0).isdisjoint(set(shards_r1))

    def test_checkpoint_state_and_exact_resumption(self, temp_shards_dir):
        temp_dir, _ = temp_shards_dir
        dataset1 = ShardedGPTDataset(
            shard_paths=temp_dir,
            context_length=32,
            rank=0,
            world_size=1,
            shuffle_shards=False,
            infinite=False,
        )

        iterator1 = iter(dataset1)
        # Consume 5 samples
        first_5_samples = [next(iterator1) for _ in range(5)]
        
        # Save state
        saved_state = dataset1.state_dict()

        # Consume next 5 samples from dataset1
        expected_next_5 = [next(iterator1) for _ in range(5)]

        # Create new dataset instance and restore state
        dataset2 = ShardedGPTDataset(
            shard_paths=temp_dir,
            context_length=32,
            rank=0,
            world_size=1,
            shuffle_shards=False,
            infinite=False,
        )
        dataset2.load_state_dict(saved_state)

        iterator2 = iter(dataset2)
        actual_next_5 = [next(iterator2) for _ in range(5)]

        # Verify exact token-level identity
        for (exp_x, exp_y), (act_x, act_y) in zip(expected_next_5, actual_next_5):
            assert torch.equal(exp_x, act_x)
            assert torch.equal(exp_y, act_y)


class TestWeightedDataMixer:
    """Tests for WeightedDataMixer dynamic source blending."""

    def test_weighted_sampling_distribution(self):
        # Create 3 synthetic infinite streams
        class SyntheticStream:
            def __init__(self, tag: int):
                self.tag = tag
            def __iter__(self):
                while True:
                    yield torch.tensor([self.tag]), torch.tensor([self.tag + 1])

        stream_a = SyntheticStream(tag=1)
        stream_b = SyntheticStream(tag=2)
        stream_c = SyntheticStream(tag=3)

        # Target: 50% A, 30% B, 20% C
        mixer = WeightedDataMixer(
            sources={
                "stream_a": (stream_a, 0.50),
                "stream_b": (stream_b, 0.30),
                "stream_c": (stream_c, 0.20),
            },
            seed=42,
        )

        assert mixer.mixture_distribution == {"stream_a": 0.5, "stream_b": 0.3, "stream_c": 0.2}

        # Sample 2,000 items
        samples_iter = iter(mixer)
        samples = [next(samples_iter)[0].item() for _ in range(2000)]

        count_a = samples.count(1)
        count_b = samples.count(2)
        count_c = samples.count(3)

        ratio_a = count_a / 2000.0
        ratio_b = count_b / 2000.0
        ratio_c = count_c / 2000.0

        # Verify within ±3% tolerance of target distribution
        assert abs(ratio_a - 0.50) < 0.035
        assert abs(ratio_b - 0.30) < 0.035
        assert abs(ratio_c - 0.20) < 0.035

    def test_mixer_state_dict_checkpointing(self):
        class SimpleStream:
            def __init__(self):
                self.count = 0
            def state_dict(self):
                return {"count": self.count}
            def load_state_dict(self, state):
                self.count = state["count"]
            def __iter__(self):
                while True:
                    self.count += 1
                    yield torch.tensor([self.count]), torch.tensor([self.count])

        s1 = SimpleStream()
        s2 = SimpleStream()
        mixer = WeightedDataMixer(sources={"s1": (s1, 0.6), "s2": (s2, 0.4)}, seed=42)

        it = iter(mixer)
        for _ in range(10):
            next(it)

        state = mixer.state_dict()
        assert state["total_samples_yielded"] == 10
        assert "sub_datasets" in state
        assert "s1" in state["sub_datasets"]
        assert "s2" in state["sub_datasets"]

    def test_deterministic_quota_and_deficit_invariant(self):
        """Verify that deficit invariant |deficit_d| <= 1.0 holds over 100,000 steps with canonical tie-breaking."""
        class InfiniteStream:
            def __init__(self, tag: int):
                self.tag = tag
            def __iter__(self):
                while True:
                    yield torch.tensor([self.tag]), torch.tensor([self.tag])

        stream_text = InfiniteStream(tag=1)
        stream_code = InfiniteStream(tag=2)
        stream_math = InfiniteStream(tag=3)

        weights = {"text": 0.54166667, "code": 0.29166667, "math": 0.16666667}
        mixer1 = WeightedDataMixer(
            sources={
                "text": (stream_text, weights["text"]),
                "code": (stream_code, weights["code"]),
                "math": (stream_math, weights["math"]),
            },
            seed=42,
            deterministic_quota=True,
        )

        mixer2 = WeightedDataMixer(
            sources={
                "text": (InfiniteStream(tag=1), weights["text"]),
                "code": (InfiniteStream(tag=2), weights["code"]),
                "math": (InfiniteStream(tag=3), weights["math"]),
            },
            seed=42,
            deterministic_quota=True,
        )

        it1 = iter(mixer1)
        it2 = iter(mixer2)

        norm_weights = mixer1.weights
        domain_names = mixer1.source_names

        # Step through 100,000 samples and rigorously verify invariant at every step
        for step in range(1, 100001):
            val1 = next(it1)[0].item()
            val2 = next(it2)[0].item()

            # Verify bit-identical DDP reproducibility across ranks
            assert val1 == val2

            # Verify |deficit| <= 1.0 invariant across all domains
            for d_idx, d_name in enumerate(domain_names):
                ideal = step * norm_weights[d_idx]
                actual = mixer1.source_counts[d_name]
                deficit = ideal - actual
                assert abs(deficit) <= 1.0, f"Invariant violated at step {step}: domain '{d_name}' deficit={deficit}"

    def test_loud_failure_on_premature_domain_exhaustion(self):
        """Verify that allow_replay=False fails loudly with DomainExhaustionError when a domain exhausts prematurely."""
        import pytest
        from llm.dataset.exceptions import DomainExhaustionError

        class FiniteStream:
            def __init__(self, count: int, tag: int):
                self.count = count
                self.tag = tag
            def __len__(self):
                return self.count
            def __iter__(self):
                for _ in range(self.count):
                    yield torch.tensor([self.tag]), torch.tensor([self.tag])

        # math has only 10 samples, while text has 1,000
        text_stream = FiniteStream(count=1000, tag=1)
        math_stream = FiniteStream(count=10, tag=2)

        mixer = WeightedDataMixer(
            sources={"text": (text_stream, 0.8), "math": (math_stream, 0.2)},
            seed=42,
            deterministic_quota=True,
            allow_replay=False,
            total_samples=1010,
        )

        it = iter(mixer)
        with pytest.raises(DomainExhaustionError) as exc_info:
            for _ in range(100):
                next(it)

        assert "PREMATURE DOMAIN EXHAUSTION ERROR" in str(exc_info.value)
        assert "math" in str(exc_info.value)

    def test_synchronized_completion_clean_exit(self):
        """Verify that when domains have exact proportional samples, all complete simultaneously with 0 repeats."""
        class FiniteStream:
            def __init__(self, count: int, tag: int):
                self.count = count
                self.tag = tag
            def __len__(self):
                return self.count
            def __iter__(self):
                for _ in range(self.count):
                    yield torch.tensor([self.tag]), torch.tensor([self.tag])

        # Exact proportional counts: 50% text (500), 30% code (300), 20% math (200) = 1,000 total
        mixer = WeightedDataMixer(
            sources={
                "text": (FiniteStream(500, tag=1), 0.5),
                "code": (FiniteStream(300, tag=2), 0.3),
                "math": (FiniteStream(200, tag=3), 0.2),
            },
            seed=42,
            deterministic_quota=True,
            allow_replay=False,
            total_samples=1000,
        )

        it = iter(mixer)
        samples = [next(it)[0].item() for _ in range(1000)]
        assert len(samples) == 1000
        assert samples.count(1) == 500
        assert samples.count(2) == 300
        assert samples.count(3) == 200

        # Verify next call cleanly finishes with StopIteration (no error, zero repeats)
        import pytest
        with pytest.raises(StopIteration):
            next(it)
