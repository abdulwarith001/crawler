"""
Unit tests for TrainingConfig and device resolution.
"""

import pytest
import torch
from llm.dataloader.config import TrainingConfig, auto_detect_device
from llm.dataloader.exceptions import InvalidConfigError


def test_training_config_defaults():
    config = TrainingConfig()
    assert config.batch_size == 32
    assert config.context_length == 512
    assert config.stride == 512
    assert config.shuffle is True
    assert config.seed == 42
    assert config.resolved_device in ["cuda", "mps", "cpu"]


def test_auto_detect_device():
    device = auto_detect_device()
    assert device in ["cuda", "mps", "cpu"]
    if torch.backends.mps.is_available():
        assert device == "mps"


def test_training_config_num_workers_zero():
    config = TrainingConfig(num_workers=0)
    assert config.persistent_workers is False
    assert config.prefetch_factor is None


def test_training_config_invalid_params():
    with pytest.raises(InvalidConfigError):
        TrainingConfig(batch_size=0)

    with pytest.raises(InvalidConfigError):
        TrainingConfig(context_length=-10)

    with pytest.raises(InvalidConfigError):
        TrainingConfig(num_workers=-1)
