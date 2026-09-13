"""
Unit tests for TrainerConfig module.
"""

import pytest
from llm.trainer.config import TrainerConfig
from llm.trainer.exceptions import InvalidTrainerConfigError


def test_trainer_config_defaults_and_effective_batch_size():
    config = TrainerConfig(batch_size=16, gradient_accumulation_steps=4)

    assert config.batch_size == 16
    assert config.gradient_accumulation_steps == 4
    assert config.effective_batch_size == 64
    assert config.epochs == 5
    assert config.learning_rate == 3e-4
    assert config.gradient_clipping == 1.0


def test_trainer_config_validation():
    # Invalid batch size
    with pytest.raises(InvalidTrainerConfigError):
        TrainerConfig(batch_size=0)

    # Invalid gradient accumulation steps
    with pytest.raises(InvalidTrainerConfigError):
        TrainerConfig(gradient_accumulation_steps=-1)

    # Invalid mixed precision option
    with pytest.raises(InvalidTrainerConfigError):
        TrainerConfig(mixed_precision="invalid_fp")

    # Invalid learning rate
    with pytest.raises(InvalidTrainerConfigError):
        TrainerConfig(learning_rate=-3e-4)
