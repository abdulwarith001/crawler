"""
Unit tests for EmbeddingStack, LanguageModelHead, WeightTying, and GPTModel end-to-end architecture.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.config import GPTConfig
from llm.gpt.embedding_stack import EmbeddingStack
from llm.gpt.exceptions import InvalidGPTConfigError
from llm.gpt.language_model_head import LanguageModelHead
from llm.gpt.model import GPTModel
from llm.gpt.statistics import GPTStatistics
from llm.gpt.validator import validate_gpt_input
from llm.gpt.weight_tying import WeightTying


def test_embedding_stack_forward():
    config = ModelConfig(vocab_size=1000, context_length=128, embedding_dim=256, num_heads=4)
    emb_stack = EmbeddingStack(config)

    assert emb_stack.tok_emb.weight.shape == (1000, 256)
    assert emb_stack.pos_emb.weight.shape == (128, 256)

    input_ids = torch.randint(0, 1000, (4, 16), dtype=torch.long)
    output = emb_stack(input_ids)

    assert output.shape == (4, 16, 256)
    assert output.dtype == torch.float32


def test_language_model_head_forward():
    config = ModelConfig(vocab_size=1000, context_length=128, embedding_dim=256, num_heads=4)
    lm_head = LanguageModelHead(config)

    assert lm_head.weight.shape == (1000, 256)

    x = torch.randn(4, 16, 256)
    logits = lm_head(x)

    assert logits.shape == (4, 16, 1000)
    assert logits.dtype == torch.float32


def test_weight_tying_verification():
    config = ModelConfig(vocab_size=500, context_length=64, embedding_dim=128, num_heads=4, tie_embeddings=True)
    emb_stack = EmbeddingStack(config)
    lm_head = LanguageModelHead(config)

    # Initial state: different memory pointers
    assert not WeightTying.is_tied(emb_stack, lm_head)

    # Apply weight tying
    WeightTying.tie(emb_stack, lm_head)

    # Verified tied state: identical memory pointers
    assert WeightTying.is_tied(emb_stack, lm_head)
    assert id(emb_stack.token_embedding.weight) == id(lm_head.weight)


def test_gpt_model_end_to_end_forward():
    config = ModelConfig(
        vocab_size=1000,
        context_length=64,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        mlp_hidden_dim=512,
        tie_embeddings=True,
    )
    model = GPTModel(config, seed=42)

    assert model.config.vocab_size == 1000
    assert model.config.num_layers == 2
    assert WeightTying.is_tied(model.embedding_stack, model.lm_head)

    input_ids = torch.randint(0, 1000, (2, 8), dtype=torch.long)
    logits, trace = model(input_ids, return_trace=True)

    assert logits.shape == (2, 8, 1000)
    assert trace["input_ids_shape"] == (2, 8)
    assert trace["embeddings_shape"] == (2, 8, 128)
    assert trace["block_0_shape"] == (2, 8, 128)
    assert trace["block_1_shape"] == (2, 8, 128)
    assert trace["logits_shape"] == (2, 8, 1000)


def test_gpt_model_validation_and_out_of_bounds():
    vocab_size = 500
    context_length = 64
    assert validate_gpt_input(torch.randint(0, 500, (2, 8)), vocab_size, context_length) is True

    # Out of bounds token ID
    invalid_ids = torch.tensor([[0, 600]])
    with pytest.raises(InvalidGPTConfigError):
        validate_gpt_input(invalid_ids, vocab_size, context_length)


def test_gpt_model_statistics():
    config = GPTConfig(vocab_size=1000, context_length=64, embedding_dim=128, num_layers=2, num_heads=4, weight_tying=True)
    model = GPTModel(config)

    stats = GPTStatistics.compute(model)

    assert stats["vocab_size"] == 1000
    assert stats["embedding_dim"] == 128
    assert stats["num_layers"] == 2
    assert stats["weight_tying"] is True
    assert stats["weights_tied_verified"] is True
    assert stats["total_parameters"] > 0


def test_gpt_model_weights_save_load():
    config = GPTConfig(vocab_size=200, context_length=32, embedding_dim=64, num_layers=2, num_heads=2, weight_tying=True)
    model_1 = GPTModel(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "gpt_model.pt")
        model_1.save_weights(file_path)

        assert os.path.exists(file_path)

        model_2 = GPTModel(config, seed=999)
        assert not torch.equal(model_1.embedding_stack.token_embedding.weight, model_2.embedding_stack.token_embedding.weight)

        model_2.load_weights(file_path)

        assert torch.equal(model_1.embedding_stack.token_embedding.weight, model_2.embedding_stack.token_embedding.weight)
        assert WeightTying.is_tied(model_2.embedding_stack, model_2.lm_head)
