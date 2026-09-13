"""
Unit tests for GPTLayerNorm module.
"""

import pytest
import torch
from llm.config.model_config import ModelConfig
from llm.normalization.config import LayerNormConfig
from llm.normalization.exceptions import InvalidNormalizationError
from llm.normalization.layer_norm import GPTLayerNorm


def test_layer_norm_forward_shape_and_normalization():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    norm = GPTLayerNorm(config)

    assert norm.embedding_dim == 768
    assert norm.weight.shape == (768,)
    assert norm.bias.shape == (768,)

    # Random activation batch (4, 16, 768) with non-zero mean and non-unit variance
    x = torch.randn(4, 16, 768) * 10.0 + 5.0
    output = norm(x)

    # Expected output shape (4, 16, 768)
    assert output.shape == (4, 16, 768)
    assert output.dtype == torch.float32

    # Verify output mean is ~0.0 and std is ~1.0 across the last dimension
    mean = output.mean(dim=-1)
    std = output.std(dim=-1, unbiased=False)

    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
    assert torch.allclose(std, torch.ones_like(std), atol=1e-3)


def test_layer_norm_custom_config():
    norm_cfg = LayerNormConfig(embedding_dim=128, eps=1e-6)
    norm = GPTLayerNorm(norm_cfg)

    x = torch.randn(2, 8, 128)
    output = norm(x)

    assert output.shape == (2, 8, 128)


def test_layer_norm_invalid_shape():
    config = ModelConfig(embedding_dim=768)
    norm = GPTLayerNorm(config)

    x_1d = torch.randn(768)
    with pytest.raises(InvalidNormalizationError):
        norm(x_1d)

    x_mismatch = torch.randn(4, 16, 512)
    with pytest.raises(InvalidNormalizationError):
        norm(x_mismatch)
