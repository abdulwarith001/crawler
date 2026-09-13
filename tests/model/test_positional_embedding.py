"""
Unit tests for LearnedPositionalEmbedding module.
"""

import pytest
import torch
from llm.config.model_config import ModelConfig
from llm.positional_embedding.config import PositionalEmbeddingConfig
from llm.positional_embedding.exceptions import PositionalDimensionError
from llm.positional_embedding.positional_embedding import LearnedPositionalEmbedding


def test_learned_positional_embedding_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    pos_emb = LearnedPositionalEmbedding(config)

    assert pos_emb.context_length == 512
    assert pos_emb.embedding_dim == 768
    assert pos_emb.weight.shape == (512, 768)

    # Position IDs batch (4, 16)
    pos_ids = torch.arange(0, 16, dtype=torch.long).unsqueeze(0).repeat(4, 1)
    output = pos_emb(pos_ids)

    # Expected output shape (4, 16, 768)
    assert output.shape == (4, 16, 768)
    assert output.dtype == torch.float32


def test_learned_positional_embedding_1d_input():
    pos_cfg = PositionalEmbeddingConfig(context_length=256, embedding_dim=128)
    pos_emb = LearnedPositionalEmbedding(pos_cfg)

    # 1D position IDs
    pos_ids_1d = torch.arange(0, 10, dtype=torch.long)
    output = pos_emb(pos_ids_1d)

    assert output.shape == (1, 10, 128)


def test_learned_positional_embedding_invalid_shape():
    config = ModelConfig()
    pos_emb = LearnedPositionalEmbedding(config)

    pos_ids_3d = torch.zeros((2, 4, 16), dtype=torch.long)
    with pytest.raises(PositionalDimensionError):
        pos_emb(pos_ids_3d)
