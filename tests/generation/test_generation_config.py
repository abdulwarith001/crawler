"""
Unit tests for GenerationConfig dataclass.
"""

import pytest
from llm.config.exceptions import InvalidModelConfigError
from llm.config.generation_config import GenerationConfig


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
