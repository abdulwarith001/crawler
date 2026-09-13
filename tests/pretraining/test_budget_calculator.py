"""
Unit tests for Budget-Chunked Pre-Training Step Calculator.
"""

import os
import tempfile
import pytest
import yaml

from cli.pretraining.budget_calculator import (
    calculate_budget,
    update_yaml_max_steps,
    inspect_checkpoint_step,
)


def test_calculate_budget_basic():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.dump({"context_length": 4096, "global_batch_size": 512}, f)
        tmp_cfg = f.name

    try:
        # $150 budget at $22/hr with 20min buffer
        res = calculate_budget(
            budget=150.0,
            hourly_rate=22.0,
            config_path=tmp_cfg,
            safety_buffer_minutes=20.0,
            tokens_per_sec=200_000.0,
        )

        assert res["budget"] == 150.0
        assert res["hourly_rate"] == 22.0
        assert res["tokens_per_step"] == 512 * 4096  # 2,097,152
        assert res["sprint_steps"] > 2000
        assert res["target_max_steps"] == res["sprint_steps"]
        assert res["current_step"] == 0
    finally:
        if os.path.exists(tmp_cfg):
            os.remove(tmp_cfg)


def test_calculate_budget_invalid_args():
    with pytest.raises(ValueError, match="Budget must be positive"):
        calculate_budget(budget=-10.0, hourly_rate=22.0)

    with pytest.raises(ValueError, match="Hourly rate must be positive"):
        calculate_budget(budget=100.0, hourly_rate=0.0)

    # Budget smaller than safety buffer
    with pytest.raises(ValueError, match="less than the requested safety buffer"):
        calculate_budget(budget=5.0, hourly_rate=22.0, safety_buffer_minutes=30.0)


def test_update_yaml_max_steps():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("preset: 1b\nlearning_rate: 0.0003\nmax_steps: 500\nepochs: 1\n")
        tmp_cfg = f.name

    try:
        # Update existing max_steps
        success = update_yaml_max_steps(tmp_cfg, 2500)
        assert success is True

        with open(tmp_cfg, "r") as f:
            content = f.read()
        assert "max_steps: 2500" in content
        assert "max_steps: 500" not in content

        # Now test when max_steps is not present initially
        with open(tmp_cfg, "w") as f:
            f.write("preset: 1b\nlearning_rate: 0.0003\n")

        success = update_yaml_max_steps(tmp_cfg, 3500)
        assert success is True

        with open(tmp_cfg, "r") as f:
            content = f.read()
        assert "max_steps: 3500" in content
    finally:
        if os.path.exists(tmp_cfg):
            os.remove(tmp_cfg)
