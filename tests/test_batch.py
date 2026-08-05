"""
Unit tests for Batch container module.
"""

import numpy as np
import pytest
import torch
from llm.dataloader.batch import Batch
from llm.dataloader.exceptions import BatchError


def test_batch_instantiation_and_properties():
    x = torch.randint(0, 32000, (8, 128), dtype=torch.long)
    y = torch.randint(0, 32000, (8, 128), dtype=torch.long)

    batch = Batch(input_ids=x, labels=y)

    assert batch.shape == (8, 128)
    assert batch.batch_size == 8
    assert batch.sequence_length == 128
    assert len(batch) == 8
    assert batch.dtype == torch.long
    assert batch.device == torch.device("cpu")

    assert torch.equal(batch["input_ids"], x)
    assert torch.equal(batch["labels"], y)


def test_batch_device_transfer():
    x = torch.ones((2, 16), dtype=torch.long)
    y = torch.ones((2, 16), dtype=torch.long)
    batch = Batch(input_ids=x, labels=y)

    # Test CPU transfer
    cpu_batch = batch.cpu()
    assert cpu_batch.device == torch.device("cpu")

    # Test MPS transfer if Apple Silicon GPU is available
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        mps_batch = batch.to("mps")
        assert mps_batch.device == torch.device("mps:0")


def test_batch_numpy_conversion():
    x = torch.tensor([[10, 20], [30, 40]], dtype=torch.long)
    y = torch.tensor([[20, 30], [40, 50]], dtype=torch.long)
    batch = Batch(input_ids=x, labels=y)

    np_dict = batch.numpy()
    assert isinstance(np_dict["input_ids"], np.ndarray)
    assert isinstance(np_dict["labels"], np.ndarray)
    assert np_dict["input_ids"].shape == (2, 2)


def test_batch_shape_validation():
    x = torch.ones((4, 16), dtype=torch.long)
    y_mismatch = torch.ones((4, 32), dtype=torch.long)

    with pytest.raises(BatchError):
        Batch(input_ids=x, labels=y_mismatch)

    x_1d = torch.ones((16,), dtype=torch.long)
    with pytest.raises(BatchError):
        Batch(input_ids=x_1d, labels=x_1d)
