"""
Unit tests for GPTDataLoader, GPTDataModule, and DevicePrefetcher modules.
"""

import os
import tempfile
import numpy as np
import pytest
import torch

from llm.dataloader.config import TrainingConfig
from llm.dataloader.dataloader import GPTDataLoader
from llm.dataloader.datamodule import GPTDataModule
from llm.dataloader.prefetcher import DevicePrefetcher
from llm.dataset.dataset import GPTDataset


def test_gpt_dataloader_iteration():
    bin_path = "data/train.bin"
    meta_path = "data/metadata.json"

    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        pytest.skip("Encoded dataset data/train.bin not found")

    config = TrainingConfig(
        batch_size=8,
        context_length=128,
        num_workers=0,
        shuffle=True,
        seed=42,
    )

    with GPTDataset(file_path=bin_path, metadata_path=meta_path, context_length=128) as dataset:
        loader = GPTDataLoader(dataset=dataset, config=config)

        assert len(loader) > 0

        # Fetch first batch
        batch = next(iter(loader))
        assert batch.shape == (8, 128)
        assert batch.dtype == torch.long
        assert torch.equal(batch.input_ids[:, 1:], batch.labels[:, :-1])


def test_gpt_datamodule():
    data_dir = "data"
    meta_path = "data/metadata.json"

    if not os.path.exists(os.path.join(data_dir, "train.bin")):
        pytest.skip("Encoded dataset data/train.bin not found")

    config = TrainingConfig(batch_size=4, context_length=64, num_workers=0)

    with GPTDataModule(dataset_dir=data_dir, metadata_path=meta_path, config=config) as module:
        train_loader = module.train_dataloader()
        val_loader = module.val_dataloader()

        assert len(train_loader) > 0
        assert len(val_loader) > 0

        train_batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))

        assert train_batch.shape == (4, 64)
        assert val_batch.shape == (4, 64)


def test_device_prefetcher():
    bin_path = "data/train.bin"
    meta_path = "data/metadata.json"

    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        pytest.skip("Encoded dataset data/train.bin not found")

    config = TrainingConfig(batch_size=4, context_length=64, num_workers=0)
    
    with GPTDataset(file_path=bin_path, metadata_path=meta_path, context_length=64) as dataset:
        loader = GPTDataLoader(dataset=dataset, config=config)

        # Test Prefetcher on CPU
        prefetcher = DevicePrefetcher(loader=loader, device="cpu")
        assert len(prefetcher) == len(loader)
        batch = next(iter(prefetcher))
        assert batch.device == torch.device("cpu")

        # Test Prefetcher on MPS if available
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_prefetcher = DevicePrefetcher(loader=loader, device="mps")
            mps_batch = next(iter(mps_prefetcher))
            assert mps_batch.device == torch.device("mps:0")
