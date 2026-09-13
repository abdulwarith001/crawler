"""
Unit test suite verifying TrainingHistoryManager experiment logging, system specs,
atomic JSON file IO, history appending, and run archiving under training/.
"""

import json
import os
import shutil
import tempfile
import unittest

from llm.config.defaults import get_preset
from llm.trainer.config import TrainerConfig
from llm.trainer.history_manager import TrainingHistoryManager


class TestTrainingHistoryManager(unittest.TestCase):
    """
    Test suite for TrainingHistoryManager atomic writes, history appending, and run archiving.
    """

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp(prefix="test_training_history_")
        self.history_mgr = TrainingHistoryManager(output_dir=self.test_dir)
        self.config = TrainerConfig(
            batch_size=8,
            gradient_accumulation_steps=4,
            learning_rate=3e-4,
            weight_decay=0.1,
            seed=42,
        )
        self.model_config = get_preset("tiny")

    def tearDown(self) -> None:
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_directory_creation_and_start_run(self) -> None:
        """
        Verify start_run creates system_info.json and run_metadata.json with correct fields.
        """
        meta = self.history_mgr.start_run(
            config=self.config,
            model_config=self.model_config,
            dataset_name="data",
            dataset_tokens=100000,
        )

        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "runs")))
        self.assertTrue(os.path.exists(self.history_mgr.system_file))
        self.assertTrue(os.path.exists(self.history_mgr.metadata_file))

        # Inspect system_info.json
        with open(self.history_mgr.system_file, "r", encoding="utf-8") as f:
            sys_info = json.load(f)
        self.assertIn("gpu_name", sys_info)
        self.assertIn("pytorch_version", sys_info)
        self.assertIn("python_version", sys_info)
        self.assertIn("hostname", sys_info)

        # Inspect run_metadata.json
        with open(self.history_mgr.metadata_file, "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        self.assertEqual(saved_meta["batch_size"], 8)
        self.assertEqual(saved_meta["gradient_accumulation"], 4)
        self.assertEqual(saved_meta["model_preset"], "tiny")
        self.assertEqual(saved_meta["learning_rate"], 3e-4)

    def test_append_history_and_update_latest(self) -> None:
        """
        Verify append_history appends records without overwriting, and update_latest updates current state.
        """
        self.history_mgr.start_run(self.config, self.model_config)

        # Append 2 history steps
        metrics1 = {
            "step": 500,
            "epoch": 1,
            "train_loss": 2.50,
            "eval_loss": 2.30,
            "perplexity": 9.97,
            "learning_rate": 3e-4,
            "gradient_norm": 0.5,
            "tokens_per_second": 20000.0,
        }
        metrics2 = {
            "step": 1000,
            "epoch": 2,
            "train_loss": 2.10,
            "eval_loss": 1.95,
            "perplexity": 7.03,
            "learning_rate": 2.5e-4,
            "gradient_norm": 0.4,
            "tokens_per_second": 22000.0,
        }

        self.history_mgr.append_history(metrics1)
        self.history_mgr.append_history(metrics2)

        # Verify training_history.json
        with open(self.history_mgr.history_file, "r", encoding="utf-8") as f:
            history = json.load(f)

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["step"], 500)
        self.assertEqual(history[1]["step"], 1000)

        # Update latest_run.json
        self.history_mgr.update_latest(
            step=1000,
            epoch=2,
            train_loss=2.10,
            eval_loss=1.95,
            best_eval_loss=1.95,
            perplexity=7.03,
            checkpoint_path="checkpoints/checkpoint_tiny_step_1000.pt",
        )

        with open(self.history_mgr.latest_file, "r", encoding="utf-8") as f:
            latest = json.load(f)

        self.assertEqual(latest["step"], 1000)
        self.assertEqual(latest["best_eval_loss"], 1.95)
        self.assertEqual(latest["checkpoint"], "checkpoints/checkpoint_tiny_step_1000.pt")

    def test_finish_run_archiving(self) -> None:
        """
        Verify finish_run creates an archive JSON under training/runs/run_<timestamp>.json.
        """
        self.history_mgr.start_run(self.config, self.model_config)

        archive_path = self.history_mgr.finish_run(
            final_step=2000,
            final_epoch=3,
            best_eval_loss=1.85,
            final_checkpoint="checkpoints/checkpoint_tiny_final.pt",
            best_checkpoint="checkpoints/best_checkpoint_tiny.pt",
            tokens_processed=1000000,
        )

        self.assertTrue(os.path.exists(archive_path))
        self.assertTrue("runs/run_" in archive_path)

        with open(archive_path, "r", encoding="utf-8") as f:
            archive = json.load(f)

        self.assertEqual(archive["final_step"], 2000)
        self.assertEqual(archive["best_eval_loss"], 1.85)
        self.assertEqual(archive["tokens_processed"], 1000000)


if __name__ == "__main__":
    unittest.main()
