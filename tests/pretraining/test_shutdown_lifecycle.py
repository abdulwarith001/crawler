"""
Unit test verifying graceful shutdown lifecycle, multi-signal shielding, and checkpoint coordination.
"""

import os
import signal
import tempfile
import unittest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import ModelConfig
from llm.gpt.model import GPTModel
from llm.trainer.config import TrainerConfig
from llm.trainer.trainer import GPTTrainer as Trainer


class TestShutdownLifecycle(unittest.TestCase):
    """
    Test shutdown lifecycle state transitions and signal safety.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = os.path.join(self.temp_dir.name, "checkpoints")

        # Create tiny model and config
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
            epochs=2,
            output_directory=self.output_dir,
            version="test_shutdown",
            mixed_precision="no",
            log_interval=1,
            compile_model=False,
        )

        # Create synthetic dataset
        x = torch.randint(0, 100, (32, 16), dtype=torch.long)
        y = torch.randint(0, 100, (32, 16), dtype=torch.long)
        dataset = TensorDataset(x, y)
        self.train_loader = DataLoader(dataset, batch_size=2, shuffle=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_signal_handler_state_only(self):
        """Verify signal handler only changes internal flags and does zero I/O."""
        model = GPTModel(self.model_config)
        trainer = Trainer(
            model=model,
            train_dataloader=self.train_loader,
            config=self.trainer_config,
            model_config=self.model_config,
        )

        self.assertEqual(trainer.state, "RUNNING")
        self.assertFalse(trainer._shutdown_requested)

        # Simulate 1st SIGINT
        os.kill(os.getpid(), signal.SIGINT)
        self.assertTrue(trainer._shutdown_requested)
        self.assertEqual(trainer.state, "SHUTDOWN_REQUESTED")

        # Simulate 2nd SIGINT (during shutdown)
        os.kill(os.getpid(), signal.SIGINT)
        self.assertTrue(trainer._shutdown_requested)
        self.assertEqual(trainer.state, "SHUTDOWN_REQUESTED")

    def test_graceful_shutdown_produces_emergency_checkpoint(self):
        """Verify graceful shutdown finishes active step and produces emergency checkpoint."""
        model = GPTModel(self.model_config)
        trainer = Trainer(
            model=model,
            train_dataloader=self.train_loader,
            config=self.trainer_config,
            model_config=self.model_config,
        )

        # Pre-set shutdown flag to simulate interrupt arriving during micro-batch
        trainer._shutdown_requested = True
        summary = trainer.train()

        # Checkpoint directory should contain emergency checkpoint
        v_dir = trainer.versioned_output_dir
        files = os.listdir(v_dir) if os.path.exists(v_dir) else []
        emergency_ckpts = [f for f in files if "emergency_step" in f]

        self.assertTrue(len(emergency_ckpts) >= 1, f"Expected emergency checkpoint, found: {files}")
        self.assertIsNotNone(summary)
        self.assertTrue(summary.get("interrupted", False))
        self.assertIn("emergency_checkpoint_path", summary)


if __name__ == "__main__":
    unittest.main()
