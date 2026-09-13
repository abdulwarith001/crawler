"""
Unit tests for ModelConfig dataclass.
"""

import pytest
from llm.config.exceptions import InvalidModelConfigError
from llm.config.model_config import ModelConfig


def test_model_config_defaults():
    config = ModelConfig()

    assert config.vocab_size == 32000
    assert config.context_length == 512
    assert config.embedding_dim == 768
    assert config.num_layers == 12
    assert config.num_heads == 12
    assert config.mlp_hidden_dim == 3072
    assert config.head_dim == 64
    assert config.dropout == 0.1
    assert config.activation == "gelu"
    assert config.bias is True
    assert config.tie_embeddings is True


def test_model_config_derived_head_dim():
    config = ModelConfig(embedding_dim=384, num_heads=6)
    assert config.head_dim == 64
    assert config.mlp_hidden_dim == 1536


def test_model_config_indivisible_heads():
    with pytest.raises(InvalidModelConfigError):
        # 768 is not divisible by 7
        ModelConfig(embedding_dim=768, num_heads=7)


def test_model_config_invalid_bounds():
    with pytest.raises(InvalidModelConfigError):
        ModelConfig(vocab_size=0)

    with pytest.raises(InvalidModelConfigError):
        ModelConfig(context_length=-10)

    with pytest.raises(InvalidModelConfigError):
        ModelConfig(dropout=1.5)
