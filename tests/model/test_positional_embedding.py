"""
Unit tests for LearnedPositionalEmbedding, PositionGenerator, PositionalInitializer, PositionalStatistics, validator, and InputEmbedding.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.positional_embedding.config import PositionalEmbeddingConfig
from llm.positional_embedding.exceptions import PositionalDimensionError, InvalidPositionIDError
from llm.positional_embedding.initializer import PositionalInitializer
from llm.positional_embedding.input_embedding import InputEmbedding
from llm.positional_embedding.position_generator import PositionGenerator
from llm.positional_embedding.positional_embedding import LearnedPositionalEmbedding
from llm.positional_embedding.statistics import PositionalStatistics
from llm.positional_embedding.validator import validate_position_ids


def test_learned_positional_embedding_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768)
    pos_emb = LearnedPositionalEmbedding(config)

    assert pos_emb.context_length == 512
    assert pos_emb.embedding_dim == 768
    assert pos_emb.weight.shape == (512, 768)

    pos_ids = torch.arange(0, 16, dtype=torch.long).unsqueeze(0).repeat(4, 1)
    output = pos_emb(pos_ids)

    assert output.shape == (4, 16, 768)
    assert output.dtype == torch.float32


def test_learned_positional_embedding_1d_input():
    pos_cfg = PositionalEmbeddingConfig(context_length=256, embedding_dim=128)
    pos_emb = LearnedPositionalEmbedding(pos_cfg)

    pos_ids_1d = torch.arange(0, 10, dtype=torch.long)
    output = pos_emb(pos_ids_1d)

    assert output.shape == (1, 10, 128)


def test_learned_positional_embedding_invalid_shape():
    config = ModelConfig()
    pos_emb = LearnedPositionalEmbedding(config)

    pos_ids_3d = torch.zeros((2, 4, 16), dtype=torch.long)
    with pytest.raises(PositionalDimensionError):
        pos_emb(pos_ids_3d)


def test_position_generator():
    pos_ids = PositionGenerator.generate(batch_size=4, seq_len=8)
    assert pos_ids.shape == (4, 8)
    assert pos_ids[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert pos_ids[3].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]

    dummy_input = torch.randint(0, 1000, (2, 12), dtype=torch.long)
    pos_ids_from_input = PositionGenerator.from_tensor(dummy_input)
    assert pos_ids_from_input.shape == (2, 12)
    assert pos_ids_from_input[0].tolist() == list(range(12))


def test_positional_initializer():
    w = torch.empty(512, 64)
    PositionalInitializer.initialize(w, scheme="normal", std=0.02, seed=42)
    assert abs(float(w.mean())) < 0.05
    assert abs(float(w.std()) - 0.02) < 0.01


def test_validate_position_ids():
    context_length = 512
    valid_ids = torch.tensor([[0, 1, 2], [10, 100, 511]], dtype=torch.long)
    assert validate_position_ids(valid_ids, context_length) is True

    # Negative position ID
    neg_ids = torch.tensor([[0, -1]], dtype=torch.long)
    with pytest.raises(InvalidPositionIDError):
        validate_position_ids(neg_ids, context_length)

    # Exceeding context length
    oob_ids = torch.tensor([[0, 512]], dtype=torch.long)
    with pytest.raises(InvalidPositionIDError):
        validate_position_ids(oob_ids, context_length)


def test_positional_statistics():
    pos_cfg = PositionalEmbeddingConfig(context_length=512, embedding_dim=128)
    pos_emb = LearnedPositionalEmbedding(pos_cfg)

    stats = PositionalStatistics.compute(pos_emb)
    assert stats["context_length"] == 512
    assert stats["embedding_dim"] == 128
    assert stats["total_parameters"] == 65536
    assert stats["memory_usage_mb"] == 0.25


def test_input_embedding_combiner():
    config = ModelConfig(vocab_size=1000, context_length=512, embedding_dim=128, num_heads=4, dropout=0.0)
    input_emb = InputEmbedding(config)

    input_ids = torch.randint(0, 1000, (4, 16), dtype=torch.long)
    output = input_emb(input_ids)

    assert output.shape == (4, 16, 128)
    assert output.dtype == torch.float32

    pos_ids = PositionGenerator.from_tensor(input_ids)
    expected = input_emb.token_embedding(input_ids) + input_emb.positional_embedding(pos_ids)
    assert torch.allclose(output, expected)


def test_input_embedding_weights_save_load():
    config = ModelConfig(vocab_size=1000, context_length=256, embedding_dim=64, num_heads=4)
    emb_1 = InputEmbedding(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "input_embedding.pt")
        emb_1.save_weights(file_path)

        assert os.path.exists(file_path)

        emb_2 = InputEmbedding(config, seed=999)
        emb_2.load_weights(file_path)

        assert torch.equal(emb_1.token_embedding.weight, emb_2.token_embedding.weight)
        assert torch.equal(emb_1.positional_embedding.weight, emb_2.positional_embedding.weight)
