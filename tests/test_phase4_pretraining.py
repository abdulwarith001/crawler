"""
Unit and Integration tests for Phase 4 Pre-Training Execution & Pilot Validation Engine.
"""

import pytest
import torch

from llm.trainer.pilot_validator import PilotValidator


class TestPilotValidator:
    """Tests for automated pre-training pilot validation."""

    def test_run_pilot_execution(self):
        # Run a 5-step pilot run
        diagnostics = PilotValidator.run_pilot(
            preset_name="tiny",
            steps=5,
            batch_size=2,
            context_length=32,
            gradient_accumulation_steps=1,
            learning_rate=1e-3,
            z_loss_weight=1e-4,
            activation_checkpointing=True,
        )

        assert diagnostics["success"] is True
        assert diagnostics["total_steps"] == 5
        assert diagnostics["tokens_processed"] == 5 * 2 * 32
        assert diagnostics["nan_or_inf_detected"] is False
        assert diagnostics["checkpoint_verified"] is True
        assert len(diagnostics["loss_history"]) == 5
        assert diagnostics["tokens_per_second"] > 0
