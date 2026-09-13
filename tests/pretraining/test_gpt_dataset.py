"""
Unit tests for PyTorch GPTDataset and DatasetBuilder modules.
"""

import os
import tempfile
import numpy as np
import pytest
import torch
from llm.dataset.dataset import GPTDataset
from llm.dataset.dataset_builder import DatasetBuilder


def test_gpt_dataset_synthetic():
    # 10 tokens
    tokens = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = os.path.join(tmp_dir, "train.bin")
        meta_path = os.path.join(tmp_dir, "metadata.json")

        tokens.tofile(bin_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write('{"vocab_size": 32000, "dtype": "uint16", "train_tokens": 10, "validation_tokens": 0}')

        # Context length = 4, stride = 4 -> 2 samples
        dataset = GPTDataset(
            file_path=bin_path,
            metadata_path=meta_path,
            context_length=4,
            stride=4,
            return_tensors="pt",
        )

        assert len(dataset) == 2

        # Sample 0
        sample_0 = dataset[0]
        x0, y0 = sample_0["input_ids"], sample_0["labels"]

        assert isinstance(x0, torch.Tensor)
        assert isinstance(y0, torch.Tensor)
        assert x0.shape == (4,)
        assert y0.shape == (4,)

        assert torch.equal(x0, torch.tensor([10, 20, 30, 40], dtype=torch.long))
        assert torch.equal(y0, torch.tensor([20, 30, 40, 50], dtype=torch.long))

        dataset.close()


def test_gpt_dataset_real_data():
    bin_path = "data/train.bin"
    meta_path = "data/metadata.json"

    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        pytest.skip("Encoded dataset data/train.bin not found")

    with GPTDataset(file_path=bin_path, metadata_path=meta_path, context_length=512) as dataset:
        assert len(dataset) > 0

        # Sample 0
        sample = dataset[0]
        x, y = sample["input_ids"], sample["labels"]

        assert x.shape == (512,)
        assert y.shape == (512,)
        assert torch.equal(x[1:], y[:-1])

        # Test DatasetBuilder stats
        stats = DatasetBuilder.compute_stats(dataset, batch_size=32)
        assert stats["total_samples"] == len(dataset)
        report = DatasetBuilder.format_report(stats)
        assert "GPT DATASET REPORT" in report
