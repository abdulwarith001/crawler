"""
Integration and serialization tests for the Model Configuration System.
"""

import os
import tempfile
import pytest
from llm.config.defaults import get_preset
from llm.config.exceptions import InvalidModelConfigError, ValidationConfigError
from llm.config.model_config import ModelConfig
from llm.config.training_config import TrainingConfig
from llm.config.validation import validate_model_config


def test_presets_validity():
    for name in ["tiny", "small", "base", "large"]:
        config = get_preset(name)
        assert validate_model_config(config) is True

    with pytest.raises(InvalidModelConfigError):
        get_preset("unknown_preset")


def test_config_serialization_json():
    config = get_preset("tiny")
    json_str = config.to_json()

    assert "vocab_size" in json_str
    assert "embedding_dim" in json_str

    reconstructed = ModelConfig.from_json(json_str)
    assert reconstructed.embedding_dim == config.embedding_dim
    assert reconstructed.num_layers == config.num_layers
    assert reconstructed.head_dim == config.head_dim


def test_config_save_and_load_file():
    config = get_preset("small")

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "model_config.json")
        config.save(file_path)

        assert os.path.exists(file_path)

        loaded_config = ModelConfig.load(file_path)
        assert loaded_config.embedding_dim == config.embedding_dim
        assert loaded_config.vocab_size == config.vocab_size


def test_parameter_estimation():
    config = get_preset("small")  # 12 layers, 768 dim, 12 heads
    params = config.estimate_parameters()

    assert params["total_parameters"] > 100_000_000  # ~110M params
    assert params["params_per_layer"] > 7_000_000

    vram = config.estimate_vram_mb(batch_size=32)
    assert vram["model_weights_vram_mb"] > 0
    assert vram["estimated_training_vram_mb"] > vram["model_weights_vram_mb"]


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
