"""
Unit tests for GPTLayerNorm, LayerNormInitializer, LayerNormStatistics, validator, and weights serialization.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.normalization.config import LayerNormConfig
from llm.normalization.exceptions import InvalidNormalizationError
from llm.normalization.initializer import LayerNormInitializer
from llm.normalization.layer_norm import GPTLayerNorm
from llm.normalization.statistics import LayerNormStatistics
from llm.normalization.validator import validate_layernorm_input


def test_layer_norm_forward_shape_and_normalization():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    norm = GPTLayerNorm(config)

    assert norm.embedding_dim == 768
    assert norm.weight.shape == (768,)
    assert norm.bias.shape == (768,)

    # Random activation batch (4, 16, 768) with non-zero mean and non-unit variance
    x = torch.randn(4, 16, 768) * 10.0 + 5.0
    output = norm(x)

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


def test_layernorm_initializer():
    config = LayerNormConfig(embedding_dim=256)
    norm = GPTLayerNorm(config)

    with torch.no_grad():
        norm.weight.fill_(5.0)
        norm.bias.fill_(2.0)

    LayerNormInitializer.initialize(norm)

    assert float(norm.weight.detach().mean()) == 1.0
    assert float(norm.bias.detach().mean()) == 0.0


def test_validate_layernorm_input():
    embedding_dim = 768
    valid_x = torch.randn(4, 16, 768)
    assert validate_layernorm_input(valid_x, embedding_dim) is True

    # 1D tensor
    invalid_1d = torch.randn(768)
    with pytest.raises(InvalidNormalizationError):
        validate_layernorm_input(invalid_1d, embedding_dim)

    # Dimension mismatch
    invalid_dim = torch.randn(4, 16, 512)
    with pytest.raises(InvalidNormalizationError):
        validate_layernorm_input(invalid_dim, embedding_dim)

    # Integer dtype
    invalid_dtype = torch.randint(0, 100, (4, 16, 768), dtype=torch.long)
    with pytest.raises(InvalidNormalizationError):
        validate_layernorm_input(invalid_dtype, embedding_dim)


def test_layernorm_statistics():
    config = LayerNormConfig(embedding_dim=128)
    norm = GPTLayerNorm(config)
    input_tensor = torch.randn(2, 8, 128) * 4.0 + 10.0

    stats = LayerNormStatistics.compute(norm, input_tensor=input_tensor)

    assert stats["embedding_dim"] == 128
    assert stats["total_parameters"] == 256
    assert stats["gamma_mean"] == 1.0
    assert stats["beta_mean"] == 0.0
    assert abs(stats["output_mean"]) < 1e-4
    assert abs(stats["output_std"] - 1.0) < 1e-3


def test_layernorm_weights_save_load():
    config = LayerNormConfig(embedding_dim=64)
    norm_1 = GPTLayerNorm(config)

    with torch.no_grad():
        norm_1.weight.fill_(2.5)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "layernorm.pt")
        norm_1.save_weights(file_path)

        assert os.path.exists(file_path)

        norm_2 = GPTLayerNorm(config)
        assert float(norm_2.weight.detach().mean()) == 1.0

        norm_2.load_weights(file_path)
        assert float(norm_2.weight.detach().mean()) == 2.5
