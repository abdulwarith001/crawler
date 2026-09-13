"""
Unit tests for ContextWindow and SampleGenerator modules.
"""

import os
import tempfile
import numpy as np
import pytest
from llm.dataset.context_window import ContextWindow
from llm.dataset.dataset_loader import DatasetLoader
from llm.dataset.exceptions import ContextLengthError
from llm.dataset.sample_generator import SampleGenerator


def test_context_window_math_stride_1():
    # tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9] (total 9 tokens)
    cw = ContextWindow(total_tokens=9, context_length=4, stride=1)
    
    # Total samples = (9 - 4) // 1 = 5
    assert cw.total_samples == 5

    assert cw.get_window_slice(0) == (0, 5)
    assert cw.get_window_slice(1) == (1, 6)
    assert cw.get_window_slice(4) == (4, 9)

    with pytest.raises(IndexError):
        cw.get_window_slice(5)


def test_context_window_math_stride_4():
    cw = ContextWindow(total_tokens=9, context_length=4, stride=4)
    assert cw.total_samples == 2

    assert cw.get_window_slice(0) == (0, 5)
    assert cw.get_window_slice(1) == (4, 9)


def test_sample_generator_shifted_targets():
    tokens = np.array([10, 22, 55, 91, 105, 200, 300, 400, 500], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = os.path.join(tmp_dir, "train.bin")
        meta_path = os.path.join(tmp_dir, "metadata.json")

        tokens.tofile(bin_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write('{"vocab_size": 32000, "dtype": "uint16", "train_tokens": 9, "validation_tokens": 0}')

        with DatasetLoader(bin_path, metadata=meta_path) as loader:
            cw = ContextWindow(total_tokens=len(loader), context_length=3, stride=1)
            sg = SampleGenerator(loader, cw)

            # Sample 0: input [10, 22, 55], label [22, 55, 91]
            sample_0 = sg.generate_sample(0)
            x0, y0 = sample_0["input_ids"], sample_0["labels"]

            assert np.array_equal(x0, [10, 22, 55])
            assert np.array_equal(y0, [22, 55, 91])

            # Verify shifted target property: y is x shifted by 1 position!
            assert np.array_equal(y0[:-1], x0[1:])
