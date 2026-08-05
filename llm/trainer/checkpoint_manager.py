"""
CheckpointManager module saving and restoring model, optimizer, scheduler, and RNG state checkpoints.
"""

import os
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.base_scheduler import BaseScheduler
from .config import TrainerConfig
from .exceptions import CheckpointError


class CheckpointManager:
    """
    State serialization manager saving and loading training checkpoints.
    """

    def __init__(self, output_dir: str = "checkpoints") -> None:
        """
        Initialize CheckpointManager.
        
        Args:
            output_dir: Directory path for saving checkpoint files.
        """
        self.output_dir = output_dir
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
    ) -> str:
        """
        Save complete training checkpoint to disk.
        
        Args:
            file_name: Target filename string.
            model: GPTModel instance.
            optimizer: GPTAdamW instance.
            scheduler: BaseScheduler instance.
            config: TrainerConfig instance.
            step: Current step integer.
            epoch: Current epoch integer.
            best_loss: Best validation loss float.
            
        Returns:
            Absolute file path string of saved checkpoint.
        """
        checkpoint_path = os.path.join(self.output_dir, file_name)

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
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_states": rng_states,
            "config": config,
        }

        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path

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
        }
