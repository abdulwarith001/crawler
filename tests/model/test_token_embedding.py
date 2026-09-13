"""
Unit tests for TokenEmbedding module.
"""

import pytest
import torch
from llm.config.model_config import ModelConfig
from llm.embedding.config import EmbeddingConfig
from llm.embedding.exceptions import EmbeddingDimensionError
from llm.embedding.token_embedding import TokenEmbedding


def test_token_embedding_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    embedding = TokenEmbedding(config)

    assert embedding.vocab_size == 32000
    assert embedding.embedding_dim == 768
    assert embedding.weight.shape == (32000, 768)

    # Input IDs batch (4, 16)
    input_ids = torch.randint(0, 32000, (4, 16), dtype=torch.long)
    output = embedding(input_ids)

    # Expected output shape (4, 16, 768)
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
