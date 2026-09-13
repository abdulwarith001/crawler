"""
Unit tests for GPTAdamW, GradientClipper, ParameterGroupBuilder, OptimizerStatistics, and serialization.
"""

import os
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.optimizer.config import OptimizerConfig
from llm.optimizer.exceptions import InvalidOptimizerError
from llm.optimizer.gradient_clipping import GradientClipper
from llm.optimizer.statistics import OptimizerStatistics
from llm.optimizer.validator import validate_optimizer_config, validate_optimizer_state


def test_adamw_parameter_updates():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=2, num_heads=2)
    model = GPTModel(config, seed=42)
    loss_fn = GPTCrossEntropyLoss(config)
    optimizer = GPTAdamW(model=model, learning_rate=1e-3, weight_decay=0.1)

    input_ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    # Capture initial weights before step
    initial_weight = model.embedding_stack.token_embedding.weight.clone()

    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = loss_fn(logits, targets)
    loss.backward()

    # Verify gradients exist
    assert model.embedding_stack.token_embedding.weight.grad is not None

    optimizer.step()

    # Verify weights changed after optimizer step
    updated_weight = model.embedding_stack.token_embedding.weight
    assert not torch.equal(initial_weight, updated_weight)


def test_gradient_clipping():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    loss_fn = GPTCrossEntropyLoss(config)

    input_ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    logits = model(input_ids)
    loss = loss_fn(logits, targets)
    loss.backward()

    # Clip gradients to max_norm=0.5
    grad_norm = GradientClipper.clip(model.parameters(), max_norm=0.5)

    assert grad_norm > 0.0

    # Calculate post-clip gradient norm
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    post_clip_norm = math_sqrt = float(sum(g.norm(2).item() ** 2 for g in grads) ** 0.5)

    assert post_clip_norm <= 0.5 + 1e-4


def test_zero_grad_set_to_none():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    loss_fn = GPTCrossEntropyLoss(config)

    input_ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    logits = model(input_ids)
    loss = loss_fn(logits, targets)
    loss.backward()

    optimizer = GPTAdamW(model=model)
    optimizer.zero_grad(set_to_none=True)

    for p in model.parameters():
        assert p.grad is None


def test_learning_rate_setter():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    optimizer = GPTAdamW(model=model, learning_rate=3e-4)

    assert optimizer.get_learning_rate() == 3e-4

    optimizer.set_learning_rate(1e-5)
    assert optimizer.get_learning_rate() == 1e-5


def test_optimizer_serialization_save_load():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    loss_fn = GPTCrossEntropyLoss(config)
    optimizer = GPTAdamW(model=model, learning_rate=1e-3)

    input_ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    logits = model(input_ids)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimizer.step()

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = os.path.join(tmp_dir, "optimizer_state.pt")
        optimizer.save(save_path)

        assert os.path.exists(save_path)

        # Create new optimizer instance and load saved state
        optimizer_2 = GPTAdamW(model=model, learning_rate=5e-4)
        optimizer_2.load(save_path)

        assert optimizer_2.get_learning_rate() == 1e-3


def test_optimizer_validation():
    valid_config = OptimizerConfig(learning_rate=3e-4, weight_decay=0.1)
    assert validate_optimizer_config(valid_config) is True

    with pytest.raises(InvalidOptimizerError):
        OptimizerConfig(learning_rate=-1.0)
