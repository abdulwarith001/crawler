"""
Unit tests for BatchCollator module.
"""

import numpy as np
import pytest
import torch
from llm.dataloader.batch import Batch
from llm.dataloader.collator import BatchCollator
from llm.dataloader.exceptions import BatchError


def test_batch_collator_dict_samples():
    collator = BatchCollator()

    samples = [
        {"input_ids": np.array([1, 2, 3], dtype=np.uint16), "labels": np.array([2, 3, 4], dtype=np.uint16)},
        {"input_ids": np.array([5, 6, 7], dtype=np.uint16), "labels": np.array([6, 7, 8], dtype=np.uint16)},
    ]

    batch = collator(samples)

    assert isinstance(batch, Batch)
    assert batch.shape == (2, 3)
    assert batch.dtype == torch.long
    assert torch.equal(batch.input_ids, torch.tensor([[1, 2, 3], [5, 6, 7]], dtype=torch.long))
    assert torch.equal(batch.labels, torch.tensor([[2, 3, 4], [6, 7, 8]], dtype=torch.long))


def test_batch_collator_tuple_samples():
    collator = BatchCollator()

    samples = [
        (torch.tensor([10, 20]), torch.tensor([20, 30])),
        (torch.tensor([30, 40]), torch.tensor([40, 50])),
    ]

    batch = collator(samples)

    assert batch.shape == (2, 2)
    assert batch.dtype == torch.long


def test_batch_collator_empty_samples():
    collator = BatchCollator()
    with pytest.raises(BatchError):
        collator([])
