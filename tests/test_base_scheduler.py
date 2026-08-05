"""
Unit tests for BaseScheduler abstract interface module.
"""

from typing import List
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.base_scheduler import BaseScheduler
from llm.scheduler.config import SchedulerConfig


class DummyScheduler(BaseScheduler):
    """Concrete test implementation of BaseScheduler."""

    def get_lr(self) -> List[float]:
        # Simple step decay rule: lr = base_lr * (1.0 / last_step)
        factor = 1.0 / max(self.last_step, 1)
        return [base_lr * factor for base_lr in self.base_lrs]


def test_base_scheduler_step_and_update():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    optimizer = GPTAdamW(model=model, learning_rate=1e-3)

    scheduler = DummyScheduler(optimizer=optimizer)

    assert scheduler.last_step == 0
    assert optimizer.get_learning_rate() == 1e-3

    # Step 1
    lrs = scheduler.step()
    assert scheduler.last_step == 1
    assert lrs[0] == 1e-3
    assert optimizer.get_learning_rate() == 1e-3

    # Step 2
    lrs = scheduler.step()
    assert scheduler.last_step == 2
    assert lrs[0] == 5e-4
    assert optimizer.get_learning_rate() == 5e-4


def test_base_scheduler_state_dict():
    config = ModelConfig(vocab_size=100, context_length=16, embedding_dim=64, num_layers=1, num_heads=2)
    model = GPTModel(config)
    optimizer = GPTAdamW(model=model, learning_rate=1e-3)

    scheduler_1 = DummyScheduler(optimizer=optimizer)
    scheduler_1.step()
    scheduler_1.step()

    state_dict = scheduler_1.state_dict()
    assert state_dict["last_step"] == 2

    # Create new scheduler and restore state
    optimizer_2 = GPTAdamW(model=model, learning_rate=1e-3)
    scheduler_2 = DummyScheduler(optimizer=optimizer_2)
    scheduler_2.load_state_dict(state_dict)

    assert scheduler_2.last_step == 2
    assert optimizer_2.get_learning_rate() == 5e-4
