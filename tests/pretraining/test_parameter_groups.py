"""
Unit tests for ParameterGroupBuilder module.
"""

import pytest
import torch
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.optimizer.exceptions import ParameterGroupError
from llm.optimizer.parameter_groups import ParameterGroupBuilder


def test_parameter_group_builder_decay_segregation():
    config = ModelConfig(
        vocab_size=1000,
        context_length=64,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        mlp_hidden_dim=512,
        tie_embeddings=True,
    )
    model = GPTModel(config)

    param_groups = ParameterGroupBuilder.build(model, weight_decay=0.1)

    assert len(param_groups) == 2
    assert param_groups[0]["weight_decay"] == 0.1
    assert param_groups[1]["weight_decay"] == 0.0

    decay_params = param_groups[0]["params"]
    no_decay_params = param_groups[1]["params"]

    # 1. Verify all decayed parameters are >= 2D
    for p in decay_params:
        assert p.dim() >= 2

    # 2. Verify all non-decayed parameters are 1D
    for p in no_decay_params:
        assert p.dim() == 1

    # 3. Verify total parameter count equals unique model parameters
    total_grouped_params = sum(p.numel() for p in decay_params) + sum(p.numel() for p in no_decay_params)
    assert total_grouped_params == model.num_parameters


def test_parameter_group_builder_no_trainable_params():
    class EmptyModule(torch.nn.Module):
        pass

    empty_model = EmptyModule()
    with pytest.raises(ParameterGroupError):
        ParameterGroupBuilder.build(empty_model, weight_decay=0.1)
