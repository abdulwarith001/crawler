"""
CheckpointManager module saving and restoring model, optimizer, scheduler, and RNG state checkpoints.
"""

import os
import re
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.base_scheduler import BaseScheduler
from .config import TrainerConfig
from .exceptions import CheckpointError


class CheckpointManager:
    """
    State serialization manager saving and loading training checkpoints with atomic file IO
    and numeric step rotation policies.
    """

    STEP_CHECKPOINT_REGEX = re.compile(r"^checkpoint_.*_step_(\d+)\.pt$")

    def __init__(self, output_dir: str = "checkpoints", max_to_keep: int = 2) -> None:
        """
        Initialize CheckpointManager.
        
        Args:
            output_dir: Directory path for saving checkpoint files.
            max_to_keep: Maximum number of periodic step checkpoints to keep on disk (default: 2).
        """
        self.output_dir = output_dir
        self.max_to_keep = max_to_keep
        os.makedirs(self.output_dir, exist_ok=True)

    def save_checkpoint(
        self,
        file_name: str,
        model: nn.Module,
        optimizer: GPTAdamW,
        scheduler: BaseScheduler,
        config: TrainerConfig,
        step: int,
        epoch: int,
        best_loss: float,
        is_periodic: bool = False,
        model_config: Optional[ModelConfig] = None,
        model_version: Optional[str] = None,
    ) -> str:
        """
        Save complete training checkpoint to disk atomically using temporary files.
        
        Args:
            file_name: Target filename string.
            model: GPTModel instance.
            optimizer: GPTAdamW instance.
            scheduler: BaseScheduler instance.
            config: TrainerConfig instance.
            step: Current step integer.
            epoch: Current epoch integer.
            best_loss: Best validation loss float.
            is_periodic: True if this is a step-based periodic checkpoint eligible for rotation deletion.
            
        Returns:
            Absolute file path string of saved checkpoint.
        """
        checkpoint_path = os.path.join(self.output_dir, file_name)
        tmp_path = checkpoint_path + ".tmp"

        # PyTorch RNG state dictionary
        rng_states = {
            "torch_seed": torch.get_rng_state(),
            "cuda_seed": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

        # Handle unwrapped compiled model if needed
        unwrapped_model = model._orig_mod if hasattr(model, "_orig_mod") else model

        checkpoint = {
            "step": step,
            "epoch": epoch,
            "best_loss": best_loss,
            "model_state_dict": unwrapped_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_states": rng_states,
            "config": config,
            "model_config": model_config.to_dict() if model_config else None,
            "model_version": model_version,
        }

        # 1. Atomic Save: Save to temporary file then replace target file
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, checkpoint_path)
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            raise CheckpointError(f"Failed to save checkpoint atomically to '{checkpoint_path}': {e}") from e
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        # 2. Verify save succeeded before rotation
        if not os.path.exists(checkpoint_path):
            raise CheckpointError(f"Atomic save verification failed: '{checkpoint_path}' does not exist.")

        # 3. Rotate periodic step checkpoints ONLY after successful save
        if (is_periodic or self.STEP_CHECKPOINT_REGEX.match(file_name)) and self.max_to_keep > 0:
            self._rotate_checkpoints()

        return checkpoint_path

    def _rotate_checkpoints(self) -> None:
        """
        Scan output directory for periodic step checkpoints, sort by integer step number,
        and delete oldest excess step files beyond max_to_keep.
        """
        if self.max_to_keep <= 0 or not os.path.exists(self.output_dir):
            return

        step_files = []
        for filename in os.listdir(self.output_dir):
            match = self.STEP_CHECKPOINT_REGEX.match(filename)
            if match:
                step_num = int(match.group(1))
                full_path = os.path.join(self.output_dir, filename)
                step_files.append((step_num, full_path, filename))

        # Sort numerically by extracted integer step number (9000 < 10000)
        step_files.sort(key=lambda item: item[0])

        # Delete oldest excess periodic step checkpoints
        while len(step_files) > self.max_to_keep:
            step_num, old_path, filename = step_files.pop(0)
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                    print(f"[CheckpointManager] Rotated checkpoint: Deleted older checkpoint '{filename}' (Step {step_num}).")
                except Exception as e:
                    print(f"[CheckpointManager Warning] Failed to delete old checkpoint '{filename}': {e}")

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[GPTAdamW] = None,
        scheduler: Optional[BaseScheduler] = None,
    ) -> Dict[str, Any]:
        """
        Load training checkpoint state into model, optimizer, and scheduler.
        
        Args:
            checkpoint_path: Path to saved .pt file.
            model: Target GPTModel instance.
            optimizer: Optional target GPTAdamW instance.
            scheduler: Optional target BaseScheduler instance.
            
        Returns:
            Metadata dictionary containing step, epoch, best_loss, and config.
        """
        if not os.path.exists(checkpoint_path):
            raise CheckpointError(f"Checkpoint file not found: '{checkpoint_path}'")

        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")

        # 1. Restore Model Weights
        unwrapped_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        unwrapped_model.load_state_dict(checkpoint["model_state_dict"])

        # 2. Restore Optimizer State if provided
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # 3. Restore Scheduler State if provided
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # 4. Restore Random Seeds if present
        if "rng_states" in checkpoint:
            rng = checkpoint["rng_states"]
            if "torch_seed" in rng and rng["torch_seed"] is not None:
                torch.set_rng_state(rng["torch_seed"])

        return {
            "step": checkpoint.get("step", 0),
            "epoch": checkpoint.get("epoch", 0),
            "best_loss": checkpoint.get("best_loss", float("inf")),
            "config": checkpoint.get("config"),
            "model_config": checkpoint.get("model_config"),
            "model_version": checkpoint.get("model_version"),
        }
