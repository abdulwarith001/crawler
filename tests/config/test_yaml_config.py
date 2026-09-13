"""
Unit tests for YAML Configuration System, CLI Merging, and Missing Config Hard-Fail Validation.
"""

import argparse
import os
import tempfile
import pytest
from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    save_resolved_config,
    validate_required_config,
)


def test_yaml_config_loading_and_saving():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yaml_path = os.path.join(tmp_dir, "test.yaml")
        data = {
            "preset": "medium",
            "batch_size": 4,
            "learning_rate": 0.00005,
        }
        save_resolved_config(data, yaml_path)
        assert os.path.exists(yaml_path)

        loaded = load_yaml_config(yaml_path)
        assert loaded["preset"] == "medium"
        assert loaded["batch_size"] == 4
        assert loaded["learning_rate"] == 0.00005


def test_merge_cli_args_overrides():
    yaml_cfg = {
        "preset": "medium",
        "batch_size": 4,
        "learning_rate": 5e-5,
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)

    test_argv = ["--batch-size", "8"]
    args = parser.parse_args(test_argv)
    merged = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=test_argv)

    assert merged["preset"] == "medium"
    assert merged["batch_size"] == 8
    assert merged["learning_rate"] == 5e-5


def test_missing_yaml_and_missing_cli_hard_fail():
    non_existent_config = "non_existent_config_12345.yaml"
    resolved_empty = {}
    required_keys = ["preset", "learning_rate", "batch_size"]

    with pytest.raises(ConfigurationError) as exc_info:
        validate_required_config(resolved_empty, required_keys, config_path=non_existent_config)

    assert "HARD CONFIGURATION FAILURE" in str(exc_info.value)
    assert "Missing required parameters" in str(exc_info.value)


def test_valid_configuration():
    resolved_valid = {
        "preset": "medium",
        "learning_rate": 5e-5,
        "batch_size": 4,
    }
    required_keys = ["preset", "learning_rate", "batch_size"]

    # Should not raise exception
    validate_required_config(resolved_valid, required_keys, config_path="config/yaml/stage1/train.yaml")
