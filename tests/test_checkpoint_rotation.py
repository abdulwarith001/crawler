"""
Unit test suite verifying CheckpointManager production checkpoint rotation,
numeric step sorting, atomic saving via .tmp files, and protected checkpoint rules.
"""

import os
import shutil
import tempfile
import unittest
import torch
import torch.nn as nn

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.scheduler_factory import SchedulerFactory
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig


class TestCheckpointRotation(unittest.TestCase):
    """
    Test suite for CheckpointManager rotation policies and file integrity rules.
    """

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp(prefix="test_ckpt_rotation_")
        self.model_config = get_preset("tiny")
        self.model = GPTModel(self.model_config)
        self.optimizer = GPTAdamW(self.model, learning_rate=3e-4)
        self.scheduler = SchedulerFactory.create(self.optimizer, strategy="constant")
        self.trainer_config = TrainerConfig(output_directory=self.test_dir)

    def tearDown(self) -> None:
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_numeric_step_sorting_and_rotation(self) -> None:
        """
        Verify rotation sorts steps numerically (e.g. 9000 < 10000) and retains only the latest 2 step checkpoints
        (3000 and 4000) when saved in sequential training order (1000, 2000, 3000, 4000).
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=2)

        # Save sequential training steps 1000, 2000, 3000, 4000
        steps = [1000, 2000, 3000, 4000]
        for step in steps:
            mgr.save_checkpoint(
                file_name=f"checkpoint_medium_step_{step}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                config=self.trainer_config,
                step=step,
                epoch=1,
                best_loss=2.5,
                is_periodic=True,
            )

        files = os.listdir(self.test_dir)
        step_files = [f for f in files if "checkpoint_medium_step_" in f]

        # Expect only the 2 highest step numbers (3000 and 4000)
        self.assertEqual(len(step_files), 2)
        self.assertIn("checkpoint_medium_step_3000.pt", step_files)
        self.assertIn("checkpoint_medium_step_4000.pt", step_files)
        self.assertNotIn("checkpoint_medium_step_1000.pt", step_files)
        self.assertNotIn("checkpoint_medium_step_2000.pt", step_files)

    def test_alphabetical_vs_numeric_sorting_case(self) -> None:
        """
        Verify numeric sorting (9000 < 10000) correctly deletes 9000 when 10000 and 11000 arrive,
        unlike alphabetical sorting where '10000' < '9000'.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=2)

        for step in [9000, 10000, 11000]:
            mgr.save_checkpoint(
                file_name=f"checkpoint_medium_step_{step}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                config=self.trainer_config,
                step=step,
                epoch=1,
                best_loss=2.5,
                is_periodic=True,
            )

        files = os.listdir(self.test_dir)
        step_files = [f for f in files if "checkpoint_medium_step_" in f]

        # Expect 10000 and 11000 to remain, 9000 deleted
        self.assertEqual(len(step_files), 2)
        self.assertIn("checkpoint_medium_step_10000.pt", step_files)
        self.assertIn("checkpoint_medium_step_11000.pt", step_files)
        self.assertNotIn("checkpoint_medium_step_9000.pt", step_files)

    def test_protected_files_are_never_deleted(self) -> None:
        """
        Verify best_checkpoint_<tag>.pt and checkpoint_<tag>_final.pt are never rotated or deleted.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=2)

        # Save best checkpoint
        mgr.save_checkpoint(
            file_name="best_checkpoint_medium.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=500,
            epoch=1,
            best_loss=2.1,
            is_periodic=False,
        )

        # Save final checkpoint
        mgr.save_checkpoint(
            file_name="checkpoint_medium_final.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=5000,
            epoch=5,
            best_loss=2.1,
            is_periodic=False,
        )

        # Save 4 periodic step checkpoints
        for step in [1000, 2000, 3000, 4000]:
            mgr.save_checkpoint(
                file_name=f"checkpoint_medium_step_{step}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                config=self.trainer_config,
                step=step,
                epoch=2,
                best_loss=2.3,
                is_periodic=True,
            )

        files = os.listdir(self.test_dir)

        # Protected files must still exist
        self.assertIn("best_checkpoint_medium.pt", files)
        self.assertIn("checkpoint_medium_final.pt", files)

        # Only latest 2 periodic step checkpoints should remain
        self.assertIn("checkpoint_medium_step_3000.pt", files)
        self.assertIn("checkpoint_medium_step_4000.pt", files)
        self.assertNotIn("checkpoint_medium_step_1000.pt", files)
        self.assertNotIn("checkpoint_medium_step_2000.pt", files)

    def test_atomic_saving_cleanup(self) -> None:
        """
        Verify checkpoint saving creates a temporary file and cleans it up cleanly after replace.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=2)

        target_file = "checkpoint_medium_step_100.pt"
        saved_path = mgr.save_checkpoint(
            file_name=target_file,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=100,
            epoch=1,
            best_loss=3.0,
            is_periodic=True,
        )

        self.assertTrue(os.path.exists(saved_path))
        self.assertFalse(os.path.exists(saved_path + ".tmp"))

    def test_find_latest_checkpoint_across_naming_conventions(self) -> None:
        """
        Verify find_latest_checkpoint correctly identifies highest valid training step across
        periodic (1000), emergency (1520), best (1400), and final (1500) naming conventions -> selects 1520.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=10)

        # 1. Periodic step 1000
        mgr.save_checkpoint(
            file_name="checkpoint_v3_step_1000.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=1000,
            epoch=0,
            best_loss=3.5,
        )

        # 2. Best loss checkpoint at step 1400
        mgr.save_checkpoint(
            file_name="best_checkpoint_v3.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=1400,
            epoch=0,
            best_loss=2.0,
        )

        # 3. Final checkpoint at step 1500
        mgr.save_checkpoint(
            file_name="checkpoint_v3_final.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=1500,
            epoch=0,
            best_loss=2.2,
        )

        # 4. Emergency checkpoint at step 1520
        mgr.save_checkpoint(
            file_name="checkpoint_v3_emergency_step_1520.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=1520,
            epoch=0,
            best_loss=2.3,
        )

        best_path, best_step = CheckpointManager.find_latest_checkpoint(self.test_dir)
        self.assertIsNotNone(best_path)
        self.assertEqual(best_step, 1520)
        self.assertTrue(best_path.endswith("checkpoint_v3_emergency_step_1520.pt"))

    def test_find_latest_checkpoint_corruption_fallback(self) -> None:
        """
        Verify find_latest_checkpoint safely ignores corrupted / 0-byte candidate files
        and falls back to the highest valid checkpoint.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=10)

        # Valid checkpoint at step 1520
        mgr.save_checkpoint(
            file_name="checkpoint_v3_emergency_step_1520.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=1520,
            epoch=0,
            best_loss=2.3,
        )

        # Corrupt 0-byte file that would fool naive filename regex
        corrupt_path_1 = os.path.join(self.test_dir, "checkpoint_v3_step_2000.pt")
        with open(corrupt_path_1, "wb") as f:
            pass  # 0 bytes

        # Truncated garbage file
        corrupt_path_2 = os.path.join(self.test_dir, "checkpoint_v3_emergency_step_3000.pt")
        with open(corrupt_path_2, "wb") as f:
            f.write(b"GARBAGE_NOT_A_TORCH_FILE")

        best_path, best_step = CheckpointManager.find_latest_checkpoint(self.test_dir)
        self.assertIsNotNone(best_path)
        self.assertEqual(best_step, 1520)
        self.assertTrue(best_path.endswith("checkpoint_v3_emergency_step_1520.pt"))

    def test_find_latest_checkpoint_topology_lock_filtering(self) -> None:
        """
        Verify find_latest_checkpoint filters out checkpoints with mismatched world_size
        when expected_world_size is specified.
        """
        mgr = CheckpointManager(output_dir=self.test_dir, max_to_keep=10)

        # Checkpoint from 8-GPU cluster at step 2000
        mgr.save_checkpoint(
            file_name="checkpoint_v3_8gpu_step_2000.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=2000,
            epoch=0,
            best_loss=2.0,
            world_size=8,
        )

        # Checkpoint from 1-GPU run at step 500
        mgr.save_checkpoint(
            file_name="checkpoint_v3_1gpu_step_500.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.trainer_config,
            step=500,
            epoch=0,
            best_loss=3.0,
            world_size=1,
        )

        # When running in 1-GPU environment, the 8-GPU checkpoint must be ignored
        best_path_1gpu, best_step_1gpu = CheckpointManager.find_latest_checkpoint(
            self.test_dir,
            expected_world_size=1,
        )
        self.assertEqual(best_step_1gpu, 500)
        self.assertTrue(best_path_1gpu.endswith("checkpoint_v3_1gpu_step_500.pt"))

        # When running in 8-GPU environment, the 8-GPU checkpoint must be selected
        best_path_8gpu, best_step_8gpu = CheckpointManager.find_latest_checkpoint(
            self.test_dir,
            expected_world_size=8,
        )
        self.assertEqual(best_step_8gpu, 2000)
        self.assertTrue(best_path_8gpu.endswith("checkpoint_v3_8gpu_step_2000.pt"))


if __name__ == "__main__":
    unittest.main()
