"""
TrainingHistoryManager module logging experiment metadata, system specs, real-time evaluation metrics,
and archived run summaries under the training/ directory.
"""

from datetime import datetime, timezone
import json
import os
import platform
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import uuid

import torch

from llm.config.model_config import ModelConfig
from .config import TrainerConfig


class TrainingHistoryManager:
    """
    Manages structured experiment history and metadata logging under the training/ directory.
    Uses atomic file IO (.tmp + os.replace) to ensure crash-safe, non-corruptible JSON writes.
    """

    def __init__(self, output_dir: str = "training") -> None:
        """
        Initialize TrainingHistoryManager.

        Args:
            output_dir: Directory path for saving history and metadata files (default: 'training').
        """
        self.output_dir = output_dir
        self.runs_dir = os.path.join(self.output_dir, "runs")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.runs_dir, exist_ok=True)

        self.history_file = os.path.join(self.output_dir, "training_history.json")
        self.metadata_file = os.path.join(self.output_dir, "run_metadata.json")
        self.latest_file = os.path.join(self.output_dir, "latest_run.json")
        self.system_file = os.path.join(self.output_dir, "system_info.json")

        self.run_id: Optional[str] = None
        self.start_timestamp: Optional[str] = None
        self.start_time_seconds: float = 0.0

    @staticmethod
    def _atomic_write_json(target_path: str, data: Any) -> None:
        """Helper to write JSON data atomically using temporary files and sync."""
        tmp_path = target_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            raise e
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def _get_git_commit(self) -> str:
        """Retrieve current git commit hash if available."""
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=2,
            )
            return res.stdout.strip()
        except Exception:
            return "unknown"

    def _infer_preset_name(self, model_config: Optional[ModelConfig]) -> str:
        """Infer model preset architecture tag."""
        if model_config is None:
            return "medium"
        if hasattr(model_config, "preset_name") and getattr(model_config, "preset_name"):
            return getattr(model_config, "preset_name")
        nl = getattr(model_config, "num_layers", 12)
        d = getattr(model_config, "embedding_dim", 768)
        if nl == 6 and d == 384:
            return "tiny"
        elif nl == 12 and d == 768:
            return "small"
        elif nl == 24 and d == 1024:
            return "medium"
        elif nl == 36 and d == 1280:
            return "large"
        return f"{nl}L_{d}d"

    def start_run(
        self,
        config: TrainerConfig,
        model_config: Optional[ModelConfig] = None,
        dataset_name: str = "data",
        dataset_tokens: int = 0,
    ) -> Dict[str, Any]:
        """
        Initialize training run: records system specs and run metadata.
        """
        self.run_id = f"run_{uuid.uuid4().hex[:8]}"
        self.start_time_seconds = time.time()
        self.start_timestamp = datetime.now(timezone.utc).isoformat()

        # 1. Generate & Write system_info.json
        gpu_name = "N/A"
        gpu_memory = "N/A"
        cuda_version = "N/A"

        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
                total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                gpu_memory = f"{total_mem_gb:.2f} GB"
                cuda_version = torch.version.cuda or "N/A"
            except Exception:
                pass

        system_info = {
            "gpu_name": gpu_name,
            "gpu_memory": gpu_memory,
            "cuda_version": cuda_version,
            "pytorch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "hostname": socket.gethostname(),
            "operating_system": f"{platform.system()} {platform.release()}",
        }
        self._atomic_write_json(self.system_file, system_info)

        # 2. Generate & Write run_metadata.json
        preset_name = self._infer_preset_name(model_config)
        context_length = getattr(model_config, "context_length", 1024) if model_config else 1024

        run_metadata = {
            "run_id": self.run_id,
            "start_time": self.start_timestamp,
            "dataset": dataset_name,
            "dataset_tokens": dataset_tokens,
            "model_preset": preset_name,
            "context_length": context_length,
            "batch_size": config.batch_size,
            "gradient_accumulation": config.gradient_accumulation_steps,
            "optimizer": "AdamW",
            "scheduler": "WarmupCosine",
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "seed": config.seed,
            "device": str(config.device),
            "compile": config.compile_model,
            "resume_checkpoint": config.resume_checkpoint or "none",
            "git_commit": self._get_git_commit(),
        }
        self._atomic_write_json(self.metadata_file, run_metadata)
        return run_metadata

    def append_history(self, metrics: Dict[str, Any]) -> None:
        """
        Append evaluation entry to training_history.json atomically.
        """
        entry = {
            "step": metrics.get("step", 0),
            "epoch": metrics.get("epoch", 0),
            "train_loss": round(metrics.get("train_loss", 0.0), 4),
            "eval_loss": round(metrics.get("eval_loss", 0.0), 4) if metrics.get("eval_loss") is not None else None,
            "perplexity": round(metrics.get("perplexity", 0.0), 2) if metrics.get("perplexity") is not None else None,
            "learning_rate": metrics.get("learning_rate", 0.0),
            "gradient_norm": round(metrics.get("gradient_norm", 0.0), 4),
            "tokens_per_second": round(metrics.get("tokens_per_second", 0.0), 1),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        history: List[Dict[str, Any]] = []
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []

        history.append(entry)
        self._atomic_write_json(self.history_file, history)

    def update_latest(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        eval_loss: Optional[float] = None,
        best_eval_loss: Optional[float] = None,
        perplexity: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        """
        Overwrite latest_run.json with current training state.
        """
        latest_data = {
            "step": step,
            "epoch": epoch,
            "best_eval_loss": round(best_eval_loss, 4) if best_eval_loss is not None else None,
            "current_eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
            "current_train_loss": round(train_loss, 4),
            "perplexity": round(perplexity, 2) if perplexity is not None else None,
            "checkpoint": checkpoint_path or "none",
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        self._atomic_write_json(self.latest_file, latest_data)

    def finish_run(
        self,
        final_step: int,
        final_epoch: int,
        best_eval_loss: float,
        final_checkpoint: str,
        best_checkpoint: str,
        tokens_processed: int = 0,
        total_duration_seconds: Optional[float] = None,
    ) -> str:
        """
        Finalize run and save archive summary to training/runs/run_<timestamp>.json.
        """
        if total_duration_seconds is not None:
            elapsed_seconds = max(1.0, float(total_duration_seconds))
        else:
            elapsed_seconds = max(1.0, time.time() - self.start_time_seconds)
        duration_hours = round(elapsed_seconds / 3600.0, 2)

        ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_file_name = f"run_{ts_str}.json"
        archive_path = os.path.join(self.runs_dir, run_file_name)

        summary = {
            "run_id": self.run_id or f"run_{ts_str}",
            "duration_hours": duration_hours,
            "best_eval_loss": round(best_eval_loss, 4) if best_eval_loss != float("inf") else None,
            "final_step": final_step,
            "final_epoch": final_epoch,
            "final_checkpoint": final_checkpoint,
            "best_checkpoint": best_checkpoint,
            "tokens_processed": tokens_processed,
        }

        self._atomic_write_json(archive_path, summary)
        return archive_path
