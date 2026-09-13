"""
Unit tests for TokenEmbedding, EmbeddingInitializer, EmbeddingStatistics, validate_token_ids, and weights serialization.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.embedding.config import EmbeddingConfig
from llm.embedding.embedding_initializer import EmbeddingInitializer
from llm.embedding.embedding_statistics import EmbeddingStatistics
from llm.embedding.embedding_utils import validate_token_ids
from llm.embedding.exceptions import EmbeddingDimensionError, InvalidTokenIDError
from llm.embedding.token_embedding import TokenEmbedding


def test_token_embedding_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    embedding = TokenEmbedding(config)

    assert embedding.vocab_size == 32000
    assert embedding.embedding_dim == 768
    assert embedding.weight.shape == (32000, 768)

    input_ids = torch.randint(0, 32000, (4, 16), dtype=torch.long)
    output = embedding(input_ids)

    assert output.shape == (4, 16, 768)
    assert output.dtype == torch.float32


def test_token_embedding_custom_config():
    embed_cfg = EmbeddingConfig(vocab_size=1000, embedding_dim=256)
    embedding = TokenEmbedding(embed_cfg)

    input_ids = torch.randint(0, 1000, (2, 8), dtype=torch.long)
    output = embedding(input_ids)

    assert output.shape == (2, 8, 256)


def test_token_embedding_invalid_shape():
    config = ModelConfig()
    embedding = TokenEmbedding(config)

    input_ids_1d = torch.randint(0, 1000, (16,), dtype=torch.long)
    with pytest.raises(EmbeddingDimensionError):
        embedding(input_ids_1d)


def test_embedding_initializer_schemes():
    w_normal = torch.empty(100, 64)
    EmbeddingInitializer.initialize(w_normal, scheme="normal", std=0.02, seed=42)
    assert abs(float(w_normal.mean())) < 0.05
    assert abs(float(w_normal.std()) - 0.02) < 0.01

    w_xavier = torch.empty(100, 64)
    EmbeddingInitializer.initialize(w_xavier, scheme="xavier_uniform")
    assert float(w_xavier.max()) > 0.0


def test_embedding_statistics():
    config = EmbeddingConfig(vocab_size=1000, embedding_dim=128)
    embedding = TokenEmbedding(config)

    stats = EmbeddingStatistics.compute(embedding)
    assert stats["vocab_size"] == 1000
    assert stats["embedding_dim"] == 128
    assert stats["total_parameters"] == 128000
    assert stats["memory_usage_mb"] == 0.49


def test_validate_token_ids():
    vocab_size = 32000
    valid_ids = torch.tensor([[10, 20, 30], [100, 200, 31999]], dtype=torch.long)
    assert validate_token_ids(valid_ids, vocab_size) is True

    # Negative token ID
    neg_ids = torch.tensor([[10, -5]], dtype=torch.long)
    with pytest.raises(InvalidTokenIDError):
        validate_token_ids(neg_ids, vocab_size)

    # Exceeding vocab size
    oob_ids = torch.tensor([[10, 32000]], dtype=torch.long)
    with pytest.raises(InvalidTokenIDError):
        validate_token_ids(oob_ids, vocab_size)


def test_embedding_weights_save_load():
    config = EmbeddingConfig(vocab_size=100, embedding_dim=32)
    emb_1 = TokenEmbedding(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        weights_path = os.path.join(tmp_dir, "embedding.pt")
        emb_1.save_weights(weights_path)

        assert os.path.exists(weights_path)

        emb_2 = TokenEmbedding(config, seed=999)
        assert not torch.equal(emb_1.weight, emb_2.weight)

        emb_2.load_weights(weights_path)
        assert torch.equal(emb_1.weight, emb_2.weight)
