"""
Unit test verifying file-based graceful shutdown mechanism ('training/STOP').
"""

import os
import tempfile
import time
import unittest
import torch
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import ModelConfig
from llm.gpt.model import GPTModel
from llm.trainer.config import TrainerConfig
from llm.trainer.trainer import GPTTrainer as Trainer


class TestFileStopShutdown(unittest.TestCase):
    """
    Test that creating a 'STOP' file cleanly triggers graceful shutdown.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = os.path.join(self.temp_dir.name, "checkpoints")
        self.stop_file = os.path.join(self.output_dir, "test_file_stop", "STOP")

        self.model_config = ModelConfig(
            vocab_size=100,
            embedding_dim=64,
            num_layers=2,
            num_heads=2,
            context_length=16,
        )
        self.trainer_config = TrainerConfig(
            batch_size=2,
            gradient_accumulation_steps=2,
            epochs=5,
            output_directory=self.output_dir,
            version="test_file_stop",
            mixed_precision="no",
            log_interval=1,
            compile_model=False,
        )

        x = torch.randint(0, 100, (64, 16), dtype=torch.long)
        y = torch.randint(0, 100, (64, 16), dtype=torch.long)
        dataset = TensorDataset(x, y)
        self.train_loader = DataLoader(dataset, batch_size=2, shuffle=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_file_stop_triggers_graceful_shutdown(self):
        model = GPTModel(self.model_config)
        trainer = Trainer(
            model=model,
            train_dataloader=self.train_loader,
            config=self.trainer_config,
            model_config=self.model_config,
        )

        # Create stop file in the versioned output directory
        os.makedirs(trainer.versioned_output_dir, exist_ok=True)
        with open(os.path.join(trainer.versioned_output_dir, "STOP"), "w") as f:
            f.write("STOP")

        summary = trainer.train()

        # Stop file should be cleaned up
        self.assertFalse(os.path.exists(os.path.join(trainer.versioned_output_dir, "STOP")))

        # Emergency checkpoint must be created
        v_dir = trainer.versioned_output_dir
        files = os.listdir(v_dir) if os.path.exists(v_dir) else []
        emergency_ckpts = [f for f in files if "emergency_step" in f]

        self.assertTrue(len(emergency_ckpts) >= 1, f"Expected emergency checkpoint, found: {files}")
        self.assertTrue(summary.get("interrupted", False))
        self.assertIn("emergency_checkpoint_path", summary)


if __name__ == "__main__":
    unittest.main()
