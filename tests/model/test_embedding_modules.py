"""
Unit tests for EmbeddingInitializer, EmbeddingStatistics, validate_token_ids, and serialization.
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
from llm.embedding.exceptions import InvalidTokenIDError
from llm.embedding.token_embedding import TokenEmbedding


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
