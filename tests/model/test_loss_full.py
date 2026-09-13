"""
Unit tests for LabelShifter, IgnoreMask, GPTCrossEntropyLoss, loss validator, and statistics.
"""

import math
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.loss.config import LossConfig
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.loss.exceptions import InvalidLossError, LabelShiftError
from llm.loss.ignore_mask import IgnoreMask
from llm.loss.label_shift import LabelShifter
from llm.loss.statistics import GPTLossStatistics
from llm.loss.validator import validate_loss_input


def test_label_shifter():
    batch_size, seq_len, vocab_size = 2, 4, 10
    logits = torch.randn(batch_size, seq_len, vocab_size)
    targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    shift_logits, shift_targets = LabelShifter.shift(logits, targets)

    assert shift_logits.shape == (2, 3, 10)
    assert shift_targets.shape == (2, 3)

    # Shifted targets must drop first position (1 and 5)
    expected_targets = torch.tensor([[2, 3, 4], [6, 7, 8]])
    assert torch.equal(shift_targets, expected_targets)


def test_label_shifter_short_sequence():
    logits = torch.randn(2, 1, 10)
    targets = torch.tensor([[1], [2]])

    with pytest.raises(LabelShiftError):
        LabelShifter.shift(logits, targets)


def test_ignore_mask():
    targets = torch.tensor([[1, 2, -100], [4, -100, -100]])
    valid_mask, valid_count, ignored_count = IgnoreMask.compute_mask(targets, ignore_index=-100)

    assert valid_count == 3
    assert ignored_count == 3
    assert torch.equal(valid_mask, torch.tensor([[True, True, False], [True, False, False]]))


def test_gpt_cross_entropy_loss_theoretical_value():
    vocab_size = 1000
    batch_size = 4
    seq_len = 16

    # Uniform zero logits (equal probability for all tokens = 1 / 1000)
    logits = torch.zeros(batch_size, seq_len, vocab_size)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))

    loss_fn = GPTCrossEntropyLoss(ignore_index=-100, shift_labels=True)
    loss = loss_fn(logits, targets)

    # Theoretical cross-entropy loss for uniform distribution = -ln(1 / V) = ln(V)
    expected_loss = math.log(vocab_size)
    assert abs(float(loss.item()) - expected_loss) < 1e-4


def test_gpt_cross_entropy_loss_with_ignore_index():
    vocab_size = 10
    logits = torch.randn(2, 4, vocab_size)
    targets = torch.tensor([[1, 2, -100, 4], [5, -100, 7, 8]])

    loss_fn = GPTCrossEntropyLoss(ignore_index=-100, shift_labels=False)
    loss = loss_fn(logits, targets)

    assert loss.dim() == 0  # Scalar loss
    assert not torch.isnan(loss)


def test_gpt_cross_entropy_loss_label_smoothing():
    vocab_size = 100
    logits = torch.randn(2, 8, vocab_size)
    targets = torch.randint(0, vocab_size, (2, 8))

    loss_fn_0 = GPTCrossEntropyLoss(label_smoothing=0.0)
    loss_fn_smooth = GPTCrossEntropyLoss(label_smoothing=0.1)

    loss_0 = loss_fn_0(logits, targets)
    loss_smooth = loss_fn_smooth(logits, targets)

    assert float(loss_smooth.item()) != float(loss_0.item())


def test_validate_loss_input():
    vocab_size = 1000
    valid_logits = torch.randn(2, 8, vocab_size)
    valid_targets = torch.randint(0, vocab_size, (2, 8))

    assert validate_loss_input(valid_logits, valid_targets, vocab_size) is True

    # Shape mismatch
    invalid_targets = torch.randint(0, vocab_size, (2, 10))
    with pytest.raises(InvalidLossError):
        validate_loss_input(valid_logits, invalid_targets, vocab_size)

    # NaN logits
    nan_logits = valid_logits.clone()
    nan_logits[0, 0, 0] = float("nan")
    with pytest.raises(InvalidLossError):
        validate_loss_input(nan_logits, valid_targets, vocab_size)


def test_loss_statistics():
    loss_tensor = torch.tensor(2.302585)  # ln(10) ≈ 2.302585
    targets = torch.tensor([[1, 2, -100], [4, 5, 6]])

    stats = GPTLossStatistics.compute(loss_tensor, targets, ignore_index=-100)

    assert stats["loss"] == 2.302585
    assert abs(stats["perplexity"] - 10.0) < 1e-2
    assert stats["valid_tokens"] == 5
    assert stats["ignored_tokens"] == 1
