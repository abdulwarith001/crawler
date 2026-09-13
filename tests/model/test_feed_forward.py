"""
Unit tests for GPTFeedForward, ActivationFactory, FeedForwardInitializer, statistics, validator, and weights serialization.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.feedforward.activation import ActivationFactory
from llm.feedforward.config import FeedForwardConfig
from llm.feedforward.exceptions import InvalidFeedForwardError
from llm.feedforward.feed_forward import GPTFeedForward
from llm.feedforward.initializer import FeedForwardInitializer
from llm.feedforward.statistics import FeedForwardStatistics
from llm.feedforward.validator import validate_ffn_input


def test_feed_forward_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768, mlp_hidden_dim=3072)
    ffn = GPTFeedForward(config)

    assert ffn.embedding_dim == 768
    assert ffn.mlp_hidden_dim == 3072
    assert ffn.fc1.weight.shape == (3072, 768)
    assert ffn.fc2.weight.shape == (768, 3072)

    x = torch.randn(4, 16, 768)
    output = ffn(x)

    assert output.shape == (4, 16, 768)
    assert output.dtype == torch.float32


def test_feed_forward_custom_config():
    ffn_cfg = FeedForwardConfig(embedding_dim=128, mlp_hidden_dim=512)
    ffn = GPTFeedForward(ffn_cfg)

    x = torch.randn(2, 8, 128)
    output = ffn(x)

    assert output.shape == (2, 8, 128)
    assert ffn.config.expansion_ratio == 4.0


def test_feed_forward_invalid_shape():
    config = ModelConfig(embedding_dim=768)
    ffn = GPTFeedForward(config)

    x_1d = torch.randn(768)
    with pytest.raises(InvalidFeedForwardError):
        ffn(x_1d)

    x_mismatch = torch.randn(4, 16, 256)
    with pytest.raises(InvalidFeedForwardError):
        ffn(x_mismatch)


def test_activation_factory():
    gelu = ActivationFactory.create("gelu")
    assert isinstance(gelu, torch.nn.GELU)

    relu = ActivationFactory.create("relu")
    assert isinstance(relu, torch.nn.ReLU)

    silu = ActivationFactory.create("silu")
    assert isinstance(silu, torch.nn.SiLU)

    with pytest.raises(InvalidFeedForwardError):
        ActivationFactory.create("unsupported_act")


def test_feedforward_initializer():
    config = FeedForwardConfig(embedding_dim=128, mlp_hidden_dim=512)
    ffn = GPTFeedForward(config)

    with torch.no_grad():
        ffn.c_fc.weight.fill_(5.0)

    FeedForwardInitializer.initialize(ffn, scheme="normal", std=0.02, seed=42)

    assert abs(float(ffn.c_fc.weight.detach().mean())) < 0.05
    assert abs(float(ffn.c_fc.weight.detach().std()) - 0.02) < 0.01


def test_validate_ffn_input():
    embedding_dim = 768
    valid_x = torch.randn(4, 16, 768)
    assert validate_ffn_input(valid_x, embedding_dim) is True

    # 1D tensor
    invalid_1d = torch.randn(768)
    with pytest.raises(InvalidFeedForwardError):
        validate_ffn_input(invalid_1d, embedding_dim)

    # NaN values
    nan_tensor = torch.randn(4, 16, 768)
    nan_tensor[0, 0, 0] = float("nan")
    with pytest.raises(InvalidFeedForwardError):
        validate_ffn_input(nan_tensor, embedding_dim)


def test_feedforward_statistics():
    config = FeedForwardConfig(embedding_dim=128, mlp_hidden_dim=512)
    ffn = GPTFeedForward(config)

    stats = FeedForwardStatistics.compute(ffn)

    assert stats["embedding_dim"] == 128
    assert stats["mlp_hidden_dim"] == 512
    assert stats["expansion_ratio"] == 4.0
    assert stats["total_parameters"] == 131712


def test_feedforward_weights_save_load():
    config = FeedForwardConfig(embedding_dim=64, mlp_hidden_dim=256)
    ffn_1 = GPTFeedForward(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "ffn.pt")
        ffn_1.save_weights(file_path)

        assert os.path.exists(file_path)

        ffn_2 = GPTFeedForward(config, seed=999)
        assert not torch.equal(ffn_1.c_fc.weight, ffn_2.c_fc.weight)

        ffn_2.load_weights(file_path)
        assert torch.equal(ffn_1.c_fc.weight, ffn_2.c_fc.weight)
