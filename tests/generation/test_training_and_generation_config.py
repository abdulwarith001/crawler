"""
Unit tests for TrainingConfig and GenerationConfig dataclasses.
"""

import pytest
from llm.config.exceptions import InvalidModelConfigError
from llm.config.generation_config import GenerationConfig
from llm.config.training_config import TrainingConfig


def test_training_config_defaults_and_effective_batch_size():
    config = TrainingConfig(batch_size=16, gradient_accumulation_steps=4)

    assert config.batch_size == 16
    assert config.learning_rate == 3e-4
    assert config.effective_batch_size == 64
    assert config.mixed_precision == "fp16"


def test_training_config_invalid_params():
    with pytest.raises(InvalidModelConfigError):
        TrainingConfig(learning_rate=-0.01)

    with pytest.raises(InvalidModelConfigError):
        TrainingConfig(batch_size=0)


def test_generation_config_defaults():
    config = GenerationConfig()

    assert config.temperature == 0.7
    assert config.top_k == 50
    assert config.top_p == 0.9
    assert config.max_new_tokens == 100
    assert config.eos_token_id == 3
    assert config.repetition_penalty == 1.1


def test_generation_config_invalid_params():
    with pytest.raises(InvalidModelConfigError):
        GenerationConfig(temperature=-0.5)

    with pytest.raises(InvalidModelConfigError):
        GenerationConfig(top_p=1.5)

    with pytest.raises(InvalidModelConfigError):
        GenerationConfig(repetition_penalty=0.5)
