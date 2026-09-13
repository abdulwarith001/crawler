"""
Unit tests for Checkpoint Compatibility and State Dictionary Validation.
"""

import os
import tempfile
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig


def test_checkpoint_compatibility_and_reloading():
    model_config = get_preset("tiny", vocab_size=32000, context_length=128)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_mgr = CheckpointManager(output_dir=tmp_dir)

        # Save checkpoint
        saved_path = ckpt_mgr.save_checkpoint(
            file_name="checkpoint_test.pt",
            model=model,
            optimizer=None,
            scheduler=None,
            config=TrainerConfig(),
            step=100,
            epoch=1,
            best_loss=2.5,
            model_config=model_config,
            model_version="v1_test",
        )

        assert os.path.exists(saved_path)

        # Reload into new model instance
        reloaded_model = GPTModel(model_config)
        meta = ckpt_mgr.load_checkpoint(saved_path, model=reloaded_model)

        assert meta["step"] == 100
        assert meta["epoch"] == 1
        assert meta["best_loss"] == 2.5
        assert meta["model_config"]["vocab_size"] == 32000


def test_checkpoint_cumulative_training_seconds():
    model_config = get_preset("tiny", vocab_size=1000, context_length=64)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_mgr = CheckpointManager(output_dir=tmp_dir)

        saved_path = ckpt_mgr.save_checkpoint(
            file_name="checkpoint_time.pt",
            model=model,
            optimizer=None,
            scheduler=None,
            config=TrainerConfig(),
            step=50,
            epoch=0,
            best_loss=3.0,
            cumulative_training_seconds=1845.5,
        )

        meta = ckpt_mgr.load_checkpoint(saved_path, model=model)
        assert meta["cumulative_training_seconds"] == 1845.5


def test_strict_topology_lock_rejection():
    import pytest
    from llm.trainer.exceptions import CheckpointError

    model_config = get_preset("tiny", vocab_size=1000, context_length=64)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_mgr = CheckpointManager(output_dir=tmp_dir)

        # Save checkpoint simulating an 8-GPU cluster
        saved_path = ckpt_mgr.save_checkpoint(
            file_name="checkpoint_8gpu.pt",
            model=model,
            optimizer=None,
            scheduler=None,
            config=TrainerConfig(),
            step=200,
            epoch=0,
            best_loss=2.8,
            world_size=8,
        )

        # In current single-process test environment, world_size is 1.
        # Resuming must be strictly rejected by the topology lock.
        with pytest.raises(CheckpointError, match="Topology Mismatch Error"):
            ckpt_mgr.load_checkpoint(saved_path, model=model)


def test_multi_rank_dataset_states():
    model_config = get_preset("tiny", vocab_size=1000, context_length=64)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_mgr = CheckpointManager(output_dir=tmp_dir)

        sample_dataset_states = {
            "rank_0": {"shard_idx": 5, "token_offset": 2500000},
            "rank_1": {"shard_idx": 5, "token_offset": 2500000},
        }

        saved_path = ckpt_mgr.save_checkpoint(
            file_name="checkpoint_multi_ds.pt",
            model=model,
            optimizer=None,
            scheduler=None,
            config=TrainerConfig(),
            step=100,
            epoch=0,
            best_loss=2.5,
            world_size=1,
            dataset_states=sample_dataset_states,
        )

        meta = ckpt_mgr.load_checkpoint(saved_path, model=model)
        assert "dataset_states" in meta
        assert meta["dataset_states"]["rank_0"]["token_offset"] == 2500000


def test_dataset_shard_fingerprint_lock():
    import numpy as np
    import pytest
    from llm.dataset.sharded_dataset import ShardedGPTDataset
    from llm.dataset.exceptions import DatasetError

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create 3 dummy shard files
        shard_paths = []
        for i in range(3):
            p = os.path.join(tmp_dir, f"shard_{i:04d}.bin")
            arr = np.arange(100, dtype=np.uint16)
            arr.tofile(p)
            shard_paths.append(p)

        ds = ShardedGPTDataset(shard_paths=shard_paths, context_length=10)
        state = ds.state_dict()
        assert state["shard_count"] == 3
        assert "shard_fingerprint" in state

        # Resuming without changes should succeed
        ds.load_state_dict(state)

        # 1. Test shard count mismatch: add an extra shard
        extra_shard = os.path.join(tmp_dir, "shard_0003.bin")
        arr = np.arange(100, dtype=np.uint16)
        arr.tofile(extra_shard)
        ds_extra = ShardedGPTDataset(shard_paths=tmp_dir, context_length=10)
        with pytest.raises(DatasetError, match="Shard Count Mismatch Error"):
            ds_extra.load_state_dict(state)

        # 2. Test shard fingerprint mismatch: same count, but renamed file
        os.remove(extra_shard)
        os.remove(shard_paths[-1])  # remove shard_0002.bin
        renamed_shard = os.path.join(tmp_dir, "shard_9999.bin")
        arr.tofile(renamed_shard)
        ds_renamed = ShardedGPTDataset(shard_paths=tmp_dir, context_length=10)
        assert len(ds_renamed.shard_files) == 3
        with pytest.raises(DatasetError, match="Shard Fingerprint Mismatch Error"):
            ds_renamed.load_state_dict(state)



