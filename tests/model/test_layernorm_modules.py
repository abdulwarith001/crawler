"""
Unit tests for LayerNormInitializer, LayerNormStatistics, validator, and weights serialization.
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


def test_layernorm_initializer():
    config = LayerNormConfig(embedding_dim=256)
    norm = GPTLayerNorm(config)

    # Mutate parameters
    with torch.no_grad():
        norm.weight.fill_(5.0)
        norm.bias.fill_(2.0)

    # Re-initialize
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
