"""
Unit tests for ResidualConnection, GPTTransformerBlock, block validator, statistics, and weights serialization.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.transformer.block_statistics import TransformerBlockStatistics
from llm.transformer.config import TransformerBlockConfig
from llm.transformer.exceptions import InvalidBlockError, ResidualMismatchError
from llm.transformer.residual import ResidualConnection
from llm.transformer.transformer_block import GPTTransformerBlock
from llm.transformer.validator import validate_block_input


def test_residual_connection():
    residual = ResidualConnection()

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    sublayer_out = torch.tensor([[0.5, 0.5], [1.0, 1.0]])

    out = residual(x, sublayer_out)
    expected = torch.tensor([[1.5, 2.5], [4.0, 5.0]])

    assert torch.equal(out, expected)

    # Shape mismatch error
    invalid_sublayer = torch.tensor([[0.5, 0.5]])
    with pytest.raises(ResidualMismatchError):
        residual(x, invalid_sublayer)


def test_transformer_block_forward():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=384, num_heads=6, num_layers=12)
    block = GPTTransformerBlock(config, block_idx=0)

    assert block.config.embedding_dim == 384
    assert block.config.num_heads == 6
    assert block.config.mlp_hidden_dim == 1536

    x = torch.randn(4, 16, 384)
    out, trace = block(x, return_trace=True)

    assert out.shape == (4, 16, 384)
    assert trace["input_shape"] == (4, 16, 384)
    assert trace["attn_shape"] == (4, 16, 384)
    assert trace["mlp_shape"] == (4, 16, 384)
    assert trace["output_shape"] == (4, 16, 384)


def test_transformer_block_statistics():
    config = TransformerBlockConfig(embedding_dim=256, num_heads=4, num_layers=12)
    block = GPTTransformerBlock(config, block_idx=1)

    stats = TransformerBlockStatistics.compute(block)

    assert stats["embedding_dim"] == 256
    assert stats["num_heads"] == 4
    assert stats["head_dim"] == 64
    assert stats["mlp_hidden_dim"] == 1024
    assert stats["num_layernorms"] == 2
    assert stats["num_residual_connections"] == 2
    assert stats["total_parameters"] > 0


def test_transformer_block_weights_save_load():
    config = TransformerBlockConfig(embedding_dim=128, num_heads=4, num_layers=6)
    block_1 = GPTTransformerBlock(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "transformer_block.pt")
        block_1.save_weights(file_path)

        assert os.path.exists(file_path)

        block_2 = GPTTransformerBlock(config, seed=999)
        assert not torch.equal(block_1.attn.c_proj.weight, block_2.attn.c_proj.weight)

        block_2.load_weights(file_path)
        assert torch.equal(block_1.attn.c_proj.weight, block_2.attn.c_proj.weight)
