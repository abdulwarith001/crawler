"""
Unit tests for TokenizerConfig, DeviceConfig, and PrecisionConfig modules.
"""

import pytest
import torch
from llm.config.device_config import DeviceConfig
from llm.config.exceptions import InvalidModelConfigError
from llm.config.precision_config import PrecisionConfig
from llm.config.tokenizer_config import TokenizerConfig


def test_tokenizer_config_defaults():
    config = TokenizerConfig()
    assert config.vocab_size == 32000
    assert config.pad_token_id == 0
    assert config.eos_token_id == 3
    assert config.special_tokens["<eos>"] == 3


def test_device_config_auto_detection():
    config = DeviceConfig(device="auto")
    assert config.device_type in ["cuda", "mps", "cpu"]
    assert isinstance(config.torch_device, torch.device)
    assert isinstance(config.device_name, str)


def test_precision_config_modes():
    fp32_cfg = PrecisionConfig(precision="fp32")
    assert fp32_cfg.torch_dtype == torch.float32
    assert fp32_cfg.use_amp is False
    assert fp32_cfg.bytes_per_param == 4

    fp16_cfg = PrecisionConfig(precision="fp16")
    assert fp16_cfg.torch_dtype == torch.float16
    assert fp16_cfg.use_amp is True
    assert fp16_cfg.bytes_per_param == 2

    bf16_cfg = PrecisionConfig(precision="bf16")
    assert bf16_cfg.torch_dtype == torch.bfloat16
    assert bf16_cfg.use_amp is True


def test_precision_config_invalid():
    with pytest.raises(InvalidModelConfigError):
        PrecisionConfig(precision="int8_unsupported")
