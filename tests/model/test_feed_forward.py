"""
Unit tests for GPTFeedForward module.
"""

import pytest
import torch
from llm.config.model_config import ModelConfig
from llm.feedforward.config import FeedForwardConfig
from llm.feedforward.exceptions import InvalidFeedForwardError
from llm.feedforward.feed_forward import GPTFeedForward


def test_feed_forward_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768, mlp_hidden_dim=3072)
    ffn = GPTFeedForward(config)

    assert ffn.embedding_dim == 768
    assert ffn.mlp_hidden_dim == 3072
    assert ffn.fc1.weight.shape == (3072, 768)
    assert ffn.fc2.weight.shape == (768, 3072)

    # Input activation batch (4, 16, 768)
    x = torch.randn(4, 16, 768)
    output = ffn(x)

    # Expected output shape (4, 16, 768)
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
