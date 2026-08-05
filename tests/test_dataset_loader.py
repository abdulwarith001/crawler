"""
Unit tests for DatasetLoader module.
"""

import os
import tempfile
import numpy as np
import pytest
from llm.dataset.dataset_loader import DatasetLoader
from llm.dataset.exceptions import DatasetFileNotFoundError, MetadataInvalidError


def test_dataset_loader_synthetic():
    tokens = np.array([10, 20, 30, 40, 50], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = os.path.join(tmp_dir, "train.bin")
        meta_path = os.path.join(tmp_dir, "metadata.json")

        tokens.tofile(bin_path)

        meta_json = (
            '{\n'
            '  "corpus_path": "test.txt",\n'
            '  "tokenizer_path": "models/tokenizer",\n'
            '  "vocab_size": 32000,\n'
            '  "dtype": "uint16",\n'
            '  "train_split": 0.95,\n'
            '  "train_tokens": 5,\n'
            '  "validation_tokens": 0\n'
            '}'
        )
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(meta_json)

        with DatasetLoader(bin_path, metadata=meta_path) as loader:
            assert len(loader) == 5
            assert loader.dtype == np.uint16
            assert loader[0] == 10
            assert loader[4] == 50


def test_dataset_loader_existing_dataset():
    bin_path = "data/train.bin"
    meta_path = "data/metadata.json"

    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        pytest.skip("Encoded dataset data/train.bin not found")

    loader = DatasetLoader(bin_path, metadata=meta_path)
    assert len(loader) == 169492881
    assert loader.dtype == np.uint16
    assert isinstance(loader[0], int)
    loader.close()


def test_dataset_loader_missing_file():
    with pytest.raises(DatasetFileNotFoundError):
        DatasetLoader("non_existent_data.bin", metadata="data/metadata.json")
