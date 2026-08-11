"""
Unit tests for Checkpoint Compatibility and State Dictionary Validation.
"""

import os
import tempfile
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig


def test_checkpoint_compatibility_and_reloading():
    model_config = get_preset("tiny", vocab_size=32000, context_length=128)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_mgr = CheckpointManager(output_dir=tmp_dir)

        # Save checkpoint
        saved_path = ckpt_mgr.save_checkpoint(
            file_name="checkpoint_test.pt",
            model=model,
            optimizer=None,
            scheduler=None,
            config=TrainerConfig(),
            step=100,
            epoch=1,
            best_loss=2.5,
            model_config=model_config,
            model_version="v1_test",
        )

        assert os.path.exists(saved_path)

        # Reload into new model instance
        reloaded_model = GPTModel(model_config)
        meta = ckpt_mgr.load_checkpoint(saved_path, model=reloaded_model)

        assert meta["step"] == 100
        assert meta["epoch"] == 1
        assert meta["best_loss"] == 2.5
        assert meta["model_config"]["vocab_size"] == 32000
