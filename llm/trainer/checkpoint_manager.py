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
from llm.trainer.distributed import (
    gather_rng_states,
    get_rank,
    get_world_size,
    is_distributed,
    is_rank_0,
    restore_rng_states,
    unwrap_model,
)
from .config import TrainerConfig
from .exceptions import CheckpointError


class CheckpointManager:
    """
    State serialization manager saving and loading training checkpoints with atomic file IO,
    step-level cursor tracking, multi-rank RNG state handling, and numeric step rotation policies.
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
        if is_rank_0():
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
        samples_consumed: int = 0,
        microsteps_consumed: int = 0,
        sampler_epoch: int = 0,
        world_size: Optional[int] = None,
        global_batch_size: Optional[int] = None,
        local_batch_size: Optional[int] = None,
        gradient_accumulation_steps: Optional[int] = None,
        tokens_per_step: Optional[int] = None,
        context_length: Optional[int] = None,
        dataset_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
        config_sha256: Optional[str] = None,
        architecture_sha256: Optional[str] = None,
        device: Optional[torch.device] = None,
        dataset_state: Optional[Dict[str, Any]] = None,
        dataset_states: Optional[Dict[str, Any]] = None,
        cumulative_training_seconds: float = 0.0,
    ) -> Optional[str]:
        """
        Save complete training checkpoint to disk atomically.
        Only Rank 0 performs disk I/O; all ranks participate in RNG gathering.
        """
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        multi_rank_rng = gather_rng_states(target_device)

        if not is_rank_0():
            return None

        checkpoint_path = os.path.join(self.output_dir, file_name)
        tmp_path = checkpoint_path + ".tmp"

        # Unwrap model from DDP and torch.compile
        raw_model = unwrap_model(model)
        model_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}

        checkpoint = {
            "step": step,
            "epoch": epoch,
            "sampler_epoch": sampler_epoch,
            "samples_consumed": samples_consumed,
            "microsteps_consumed": microsteps_consumed,
            "optimizer_steps": step,
            "best_loss": best_loss,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_states": multi_rank_rng,
            "config": config,
            "model_config": model_config.to_dict() if model_config else None,
            "model_version": model_version,
            "world_size": world_size or get_world_size(),
            "global_batch_size": global_batch_size,
            "local_batch_size": local_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "tokens_per_step": tokens_per_step,
            "context_length": context_length,
            "dataset_sha256": dataset_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "config_sha256": config_sha256,
            "architecture_sha256": architecture_sha256,
            "dataset_state": dataset_state,
            "dataset_states": dataset_states or ({"rank_0": dataset_state} if dataset_state else None),
            "cumulative_training_seconds": float(cumulative_training_seconds),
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
            raise CheckpointError(f"Failed to write atomic checkpoint '{checkpoint_path}': {e}")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        # 2. Maintain latest symlink
        latest_link = os.path.join(self.output_dir, "latest.pt")
        try:
            if os.path.islink(latest_link) or os.path.exists(latest_link):
                os.remove(latest_link)
            os.symlink(os.path.basename(checkpoint_path), latest_link)
        except Exception:
            pass

        # 3. Rotate Old Periodic Checkpoints
        if is_periodic or self.STEP_CHECKPOINT_REGEX.match(file_name):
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

        # Sort numerically by extracted integer step number
        step_files.sort(key=lambda item: item[0])

        while len(step_files) > self.max_to_keep:
            step_num, old_path, filename = step_files.pop(0)
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                    print(f"[CheckpointManager] Rotated checkpoint: Deleted older checkpoint '{filename}' (Step {step_num}).")
                except Exception as e:
                    print(f"[CheckpointManager Warning] Failed to delete old checkpoint '{filename}': {e}")

    def _rotate_periodic_checkpoints(self) -> None:
        self._rotate_checkpoints()

    @staticmethod
    def validate_architecture_compatibility(
        checkpoint_cfg: Dict[str, Any],
        target_cfg: ModelConfig,
    ) -> None:
        """
        Strict field-by-field verification of model architecture compatibility.
        Fails fast with detailed diff before PyTorch attempts weights loading.
        """
        critical_fields = [
            "num_layers",
            "embedding_dim",
            "mlp_hidden_dim",
            "num_heads",
            "num_kv_heads",
            "activation",
            "norm_type",
            "rotary_embeddings",
            "tie_embeddings",
            "vocab_size",
        ]
        mismatches = []
        for fld in critical_fields:
            if fld in checkpoint_cfg and hasattr(target_cfg, fld):
                ckpt_val = checkpoint_cfg[fld]
                target_val = getattr(target_cfg, fld)
                # Normalize types for comparison (e.g. str vs lowercase)
                if isinstance(ckpt_val, str) and isinstance(target_val, str):
                    if ckpt_val.lower() != target_val.lower():
                        mismatches.append(f"  • {fld}: Checkpoint='{ckpt_val}' vs Target='{target_val}'")
                elif ckpt_val != target_val:
                    mismatches.append(f"  • {fld}: Checkpoint={ckpt_val} vs Target={target_val}")

        if mismatches:
            err_msg = (
                "\n❌ [Architecture Incompatibility Error] Checkpoint architecture does not match target model preset:\n"
                + "\n".join(mismatches)
                + "\n👉 Ensure the target preset architecture matches the checkpoint before resuming or annealing."
            )
            raise CheckpointError(err_msg)

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[GPTAdamW] = None,
        scheduler: Optional[BaseScheduler] = None,
        device: Optional[torch.device] = None,
        force_resume: bool = False,
        weights_only: bool = False,
        target_model_config: Optional[ModelConfig] = None,
    ) -> Dict[str, Any]:
        """
        Load training checkpoint state into model, optimizer, and scheduler.
        Supports weights_only transfer for specialist annealing stages.
        """
        if not os.path.exists(checkpoint_path):
            raise CheckpointError(f"Checkpoint file not found: '{checkpoint_path}'")

        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")

        # 0. Architecture Compatibility Verification
        ckpt_model_cfg = checkpoint.get("model_config")
        if ckpt_model_cfg and isinstance(ckpt_model_cfg, dict):
            resolved_target_cfg = target_model_config or getattr(model, "model_config", None)
            if resolved_target_cfg:
                self.validate_architecture_compatibility(ckpt_model_cfg, resolved_target_cfg)

        # 1. Restore Model Weights onto unwrapped model
        raw_model = unwrap_model(model)
        state_dict = checkpoint["model_state_dict"]
        clean_state_dict = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
        raw_model.load_state_dict(clean_state_dict)

        # 2. Weights-Only Transfer (Specialist Annealing): Bypass optimizer/scheduler/step restore
        if weights_only:
            if is_rank_0():
                print(f"[CheckpointManager] 🎯 Weights-only transfer initialized from '{checkpoint_path}'.")
                print("                     Optimizer, scheduler, and step count reset for fresh annealing schedule (step = 0).")
            return {
                "step": 0,
                "epoch": 0,
                "sampler_epoch": 0,
                "samples_consumed": 0,
                "microsteps_consumed": 0,
                "optimizer_steps": 0,
                "best_loss": float("inf"),
                "weights_only": True,
            }

        # 3. Restore Optimizer State if provided
        if optimizer is not None and "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # 4. Restore Scheduler State if provided
        if scheduler is not None and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # 5. Restore Multi-Rank RNG States
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if "rng_states" in checkpoint and checkpoint["rng_states"]:
            restore_rng_states(checkpoint["rng_states"], rank=get_rank(), device=target_device)
        elif "torch_seed" in checkpoint.get("rng_states", {}):
            torch.set_rng_state(checkpoint["rng_states"]["torch_seed"])

        # Strict Topology Lock: Enforce exact world_size matching
        ckpt_world_size = checkpoint.get("world_size")
        current_world_size = get_world_size()
        if ckpt_world_size is not None and ckpt_world_size != current_world_size and not force_resume:
            raise CheckpointError(
                f"\n❌ [Topology Mismatch Error] Cannot resume training:\n"
                f"Checkpoint was saved with world_size={ckpt_world_size} GPU(s), but current environment has world_size={current_world_size} GPU(s).\n"
                f"Strict Topology Lock is active to prevent shard assignment collisions and token drift.\n"
                f"Please launch your training run on exactly {ckpt_world_size} GPU(s) (e.g. torchrun --nproc_per_node={ckpt_world_size})."
            )

        return {
            "step": checkpoint.get("step", 0),
            "epoch": checkpoint.get("epoch", 0),
            "sampler_epoch": checkpoint.get("sampler_epoch", checkpoint.get("epoch", 0)),
            "samples_consumed": checkpoint.get("samples_consumed", 0),
            "microsteps_consumed": checkpoint.get("microsteps_consumed", 0),
            "optimizer_steps": checkpoint.get("optimizer_steps", checkpoint.get("step", 0)),
            "best_loss": checkpoint.get("best_loss", float("inf")),
            "config": checkpoint.get("config"),
            "model_config": checkpoint.get("model_config"),
            "model_version": checkpoint.get("model_version"),
            "world_size": checkpoint.get("world_size", 1),
            "global_batch_size": checkpoint.get("global_batch_size"),
            "local_batch_size": checkpoint.get("local_batch_size"),
            "gradient_accumulation_steps": checkpoint.get("gradient_accumulation_steps"),
            "tokens_per_step": checkpoint.get("tokens_per_step"),
            "context_length": checkpoint.get("context_length"),
            "dataset_sha256": checkpoint.get("dataset_sha256"),
            "tokenizer_sha256": checkpoint.get("tokenizer_sha256"),
            "dataset_state": checkpoint.get("dataset_state"),
            "dataset_states": checkpoint.get("dataset_states"),
            "cumulative_training_seconds": checkpoint.get("cumulative_training_seconds", 0.0),
        }

    @classmethod
    def find_latest_checkpoint(
        cls,
        checkpoint_dir: str,
        version: Optional[str] = None,
        expected_world_size: Optional[int] = None,
    ) -> Tuple[Optional[str], int]:
        """
        Scan checkpoint directory and subdirectories to automatically detect the latest
        valid resumable checkpoint across all naming conventions:
        - Periodic step checkpoints: checkpoint_*_step_1000.pt
        - Emergency / Ctrl+C checkpoints: checkpoint_*_emergency_step_1520.pt
        - Best loss checkpoints: best_checkpoint_*.pt
        - Final checkpoints: checkpoint_*_final.pt
        - Standard aliases: latest.pt, checkpoint_step_*.pt, etc.

        Robustness Guarantees:
        1. Metadata-First Validation: Reads embedded metadata rather than trusting filename sorting.
        2. Corruption Resilience: Zero-byte or corrupt/truncated files are caught and skipped,
           automatically falling back to the highest valid checkpoint.
        3. Strict Topology Enforcement: If expected_world_size is provided, checkpoints saved
           with a conflicting world_size are skipped so they don't violate topology locks.
        4. Semantics & Priority: Selects the highest valid training-progress step. If a standard
           training checkpoint and a best_checkpoint have the same step, the standard training
           checkpoint is preferred.

        Returns:
            (checkpoint_filepath, highest_global_step) or (None, 0) if no valid checkpoint exists.
        """
        if not checkpoint_dir:
            return None, 0

        candidate_dirs = [checkpoint_dir]
        if version:
            candidate_dirs.append(os.path.join(checkpoint_dir, version))
            clean_ver = f"v{version.lstrip('v')}" if not version.startswith("v") else version
            candidate_dirs.append(os.path.join(checkpoint_dir, clean_ver))

        all_pt_files = []
        seen_paths = set()

        for c_dir in candidate_dirs:
            if not os.path.exists(c_dir):
                continue
            for root, _, filenames in os.walk(c_dir):
                for fname in filenames:
                    if fname.endswith(".pt") and not fname.endswith(".tmp"):
                        full_p = os.path.abspath(os.path.join(root, fname))
                        real_p = os.path.realpath(full_p)
                        target_p = real_p if os.path.exists(real_p) else full_p
                        if target_p not in seen_paths:
                            seen_paths.add(target_p)
                            all_pt_files.append(target_p)

        if not all_pt_files:
            return None, 0

        step_regex = re.compile(r"(?:emergency_)?step_(\d+)", re.IGNORECASE)

        candidates = []
        for p in all_pt_files:
            fname = os.path.basename(p)

            # 1. Skip 0-byte or inaccessible files
            try:
                if os.path.getsize(p) == 0:
                    continue
            except OSError:
                continue

            # 2. Safely load checkpoint metadata
            try:
                meta = torch.load(p, map_location="cpu", weights_only=False)
            except Exception as err:
                if is_rank_0():
                    print(f"[Auto-Resume Warning] Skipping corrupt or unreadable checkpoint '{fname}': {err}")
                continue

            # 3. Validate resumable payload structure
            if not isinstance(meta, dict) or "model_state_dict" not in meta:
                continue

            # 4. Filter by expected_world_size if specified
            if expected_world_size is not None:
                ckpt_ws = meta.get("world_size")
                if ckpt_ws is not None and ckpt_ws != expected_world_size:
                    if is_rank_0():
                        print(
                            f"[Auto-Resume Info] Skipping checkpoint '{fname}': world_size={ckpt_ws} "
                            f"conflicts with current environment world_size={expected_world_size}."
                        )
                    continue

            # 5. Extract embedded global training step
            step_num = meta.get("step") or meta.get("optimizer_steps") or meta.get("global_step")
            if step_num is None:
                match = step_regex.search(fname)
                if match:
                    try:
                        step_num = int(match.group(1))
                    except (ValueError, TypeError):
                        step_num = 0
                else:
                    step_num = 0

            # 6. Tie-breaker preference: prefer standard training checkpoint over best_checkpoint or alias
            is_best = fname.startswith("best_")
            is_alias = fname == "latest.pt" or os.path.islink(p)
            preference = -1 if is_alias else (0 if is_best else 1)

            try:
                mtime = os.path.getmtime(p)
            except OSError:
                mtime = 0.0

            candidates.append({
                "path": p,
                "filename": fname,
                "step": int(step_num),
                "preference": preference,
                "mtime": mtime,
            })

        if not candidates:
            return None, 0

        # Sort by step descending, then standard vs best preference descending, then mtime descending
        candidates.sort(key=lambda x: (x["step"], x["preference"], x["mtime"]), reverse=True)

        best = candidates[0]
        return best["path"], best["step"]
