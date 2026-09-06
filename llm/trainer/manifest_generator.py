"""
ManifestGenerator module: automatically builds and saves a comprehensive model_manifest.json
capturing model architecture, dataset, training configuration, hardware, results,
test evaluation, and reproducibility metadata.
"""

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import TrainerConfig


class ManifestGenerator:
    """
    Generates and manages model_manifest.json files alongside checkpoints.
    
    Handles:
    - Auto-incrementing model versioning (v1, v2, v3...)
    - Model name generation (V1_GPT_SMALL, V2_GPT_TINY, etc.)
    - Full architecture, dataset, training, hardware, and results metadata
    - Reproducibility hashes and git state
    """

    def __init__(self, output_dir: str = "checkpoints") -> None:
        """
        Initialize ManifestGenerator.

        Args:
            output_dir: Versioned checkpoint output directory (e.g. 'checkpoints/v1').
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.manifest_path = os.path.join(self.output_dir, "model_manifest.json")
        self.training_start_time: Optional[float] = None
        self.training_start_timestamp: Optional[str] = None
        self.peak_memory_mb: float = 0.0

    # ─── Versioning ───────────────────────────────────────────────────

    @staticmethod
    def get_next_version(base_dir: str = "checkpoints") -> int:
        """
        Scan base_dir for versioned subdirectories (e.g. v1, v2, v3) or manifests
        and return the next version integer.
        """
        max_ver = 0
        if os.path.exists(base_dir):
            for entry in os.listdir(base_dir):
                full_path = os.path.join(base_dir, entry)
                if os.path.isdir(full_path):
                    match = re.match(r"^v(\d+)(?:_.*)?$", entry, re.IGNORECASE)
                    if match:
                        ver = int(match.group(1))
                        if ver > max_ver:
                            max_ver = ver
                    manifest_file = os.path.join(full_path, "model_manifest.json")
                    if os.path.exists(manifest_file):
                        try:
                            with open(manifest_file, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            ver_str = data.get("model", {}).get("model_version", "v0")
                            m = re.search(r"v(\d+)", ver_str, re.IGNORECASE)
                            if m:
                                ver = int(m.group(1))
                                if ver > max_ver:
                                    max_ver = ver
                        except Exception:
                            pass
        return max_ver + 1

    def generate_model_name(self, preset_name: str, version: Any) -> str:
        """
        Generate model name in format V{n}_GPT_{PRESET}.
        
        Examples: V1_GPT_SMALL, V2_GPT_TINY, V3_GPT_MEDIUM
        """
        preset_upper = preset_name.upper() if preset_name else "CUSTOM"
        ver_str = str(version)
        match = re.search(r"(\d+)", ver_str)
        ver_num = match.group(1) if match else ver_str
        return f"V{ver_num}_GPT_{preset_upper}"

    # ─── Training Lifecycle ───────────────────────────────────────────

    def start_training(self) -> None:
        """Record training start time. Call at beginning of train()."""
        self.training_start_time = time.time()
        self.training_start_timestamp = datetime.now(timezone.utc).isoformat()

    def update_peak_memory(self) -> None:
        """Update peak GPU memory usage if CUDA is available."""
        if torch.cuda.is_available():
            try:
                peak_bytes = torch.cuda.max_memory_allocated()
                self.peak_memory_mb = round(peak_bytes / (1024 * 1024), 2)
            except Exception:
                pass

    # ─── Data Collection ──────────────────────────────────────────────

    @staticmethod
    def _infer_preset_name(model_config: ModelConfig) -> str:
        """Infer preset name from model architecture dimensions."""
        nl = model_config.num_layers
        d = model_config.embedding_dim
        if nl == 6 and d == 384:
            return "tiny"
        elif nl == 12 and d == 768:
            return "small"
        elif nl == 24 and d == 1024:
            return "medium"
        elif nl == 36 and d == 1280:
            return "large"
        return f"{nl}L_{d}d"

    @staticmethod
    def count_parameters(model: nn.Module) -> Dict[str, int]:
        """
        Count parameters directly from instantiated model.

        Returns:
            Dict with total, trainable, non_trainable, and embedding parameter counts.
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable = total - trainable

        # Count embedding parameters specifically
        embedding_params = 0
        for name, p in model.named_parameters():
            if "embedding" in name.lower() or "embed" in name.lower():
                embedding_params += p.numel()

        return {
            "total": total,
            "trainable": trainable,
            "non_trainable": non_trainable,
            "embedding": embedding_params,
        }

    @staticmethod
    def _get_git_info() -> Dict[str, Any]:
        """Retrieve git commit SHA and dirty status."""
        info = {"commit_sha": "unknown", "dirty": False}
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True, timeout=2,
            )
            info["commit_sha"] = res.stdout.strip()
        except Exception:
            pass
        try:
            res = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, check=True, timeout=2,
            )
            info["dirty"] = len(res.stdout.strip()) > 0
        except Exception:
            pass
        return info

    @staticmethod
    def _get_hardware_info() -> Dict[str, Any]:
        """Collect hardware and runtime environment information."""
        hw: Dict[str, Any] = {
            "device": "cpu",
            "gpu_name": None,
            "num_devices": 0,
            "available_memory_gb": None,
            "pytorch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "cuda_available": torch.cuda.is_available(),
            "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
            "hostname": socket.gethostname(),
            "os": f"{platform.system()} {platform.release()}",
        }

        if torch.cuda.is_available():
            hw["device"] = "cuda"
            hw["gpu_name"] = torch.cuda.get_device_name(0)
            hw["num_devices"] = torch.cuda.device_count()
            try:
                total_mem = torch.cuda.get_device_properties(0).total_memory
                hw["available_memory_gb"] = round(total_mem / (1024 ** 3), 2)
            except Exception:
                pass
            hw["cuda_version"] = torch.version.cuda or "N/A"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            hw["device"] = "mps"
            hw["num_devices"] = 1

        return hw

    @staticmethod
    def _load_dataset_metadata(dataset_dir: str = "data") -> Dict[str, Any]:
        """Load dataset metadata from data/metadata.json if it exists."""
        meta_path = os.path.join(dataset_dir, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    @staticmethod
    def _format_param_count(count: int) -> str:
        """Format parameter count for human readability: 124,439,808 (124.44M)."""
        if count >= 1_000_000_000:
            return f"{count:,} ({count / 1_000_000_000:.2f}B)"
        elif count >= 1_000_000:
            return f"{count:,} ({count / 1_000_000:.2f}M)"
        elif count >= 1_000:
            return f"{count:,} ({count / 1_000:.2f}K)"
        return f"{count:,}"

    # ─── Manifest Generation ─────────────────────────────────────────

    def build_manifest(
        self,
        model: nn.Module,
        model_config: ModelConfig,
        trainer_config: TrainerConfig,
        preset_name: Optional[str] = None,
        version_str: Optional[str] = None,
        dataset_dir: str = "data",
        training_results: Optional[Dict[str, Any]] = None,
        test_evaluation: Optional[Dict[str, Any]] = None,
        resolved_config: Optional[Dict[str, Any]] = None,
        total_duration_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Build the complete model manifest dictionary.

        Args:
            model: Instantiated GPTModel nn.Module.
            model_config: ModelConfig instance.
            trainer_config: TrainerConfig instance.
            preset_name: Optional preset name override.
            dataset_dir: Path to dataset directory containing metadata.json.
            training_results: Optional dict of training result metrics.
            test_evaluation: Optional dict of test evaluation metrics.

        Returns:
            Complete manifest dictionary.
        """
        # Version & naming
        preset = preset_name or self._infer_preset_name(model_config)
        ver_tag = version_str or os.path.basename(self.output_dir)
        model_version = ver_tag if (ver_tag.startswith("v") or ver_tag.startswith("V")) else f"v{ver_tag}"
        model_name = self.generate_model_name(preset, model_version)

        # Parameter counts from live model
        param_counts = self.count_parameters(model)

        # Dataset metadata
        ds_meta = self._load_dataset_metadata(dataset_dir)

        # Hardware
        hw = self._get_hardware_info()

        # Git info
        git_info = self._get_git_info()

        # Training timing
        training_end_time = datetime.now(timezone.utc).isoformat()
        duration_seconds = 0.0
        if total_duration_seconds is not None:
            duration_seconds = round(float(total_duration_seconds), 2)
        elif self.training_start_time:
            duration_seconds = round(time.time() - self.training_start_time, 2)

        self.update_peak_memory()

        # ── Build manifest ──
        manifest: Dict[str, Any] = {
            "manifest_version": "1.0",
            "generated_at": training_end_time,

            "model": {
                "model_name": model_name,
                "model_version": model_version,
                "preset_name": preset,
                "total_parameters": param_counts["total"],
                "total_parameters_human": self._format_param_count(param_counts["total"]),
                "trainable_parameters": param_counts["trainable"],
                "non_trainable_parameters": param_counts["non_trainable"],
                "total_embedding_parameters": param_counts["embedding"],
                "vocab_size": model_config.vocab_size,
                "embedding_dim": model_config.embedding_dim,
                "num_layers": model_config.num_layers,
                "num_heads": model_config.num_heads,
                "num_kv_heads": model_config.num_heads,  # Same as num_heads (no GQA yet)
                "head_dim": model_config.head_dim,
                "mlp_dim": model_config.mlp_hidden_dim,
                "context_length": model_config.context_length,
                "positional_encoding": "rotary" if model_config.rotary_embeddings else "learned",
                "normalization": "LayerNorm",
                "activation": model_config.activation,
                "attention_implementation": "FlashAttention (SDPA)" if model_config.flash_attention else "Standard",
                "dropout": model_config.dropout,
                "tie_embeddings": model_config.tie_embeddings,
            },

            "dataset": {
                "dataset_name": ds_meta.get("corpus_path", dataset_dir),
                "corpus_path": ds_meta.get("corpus_path", ""),
                "corpus_sha256": ds_meta.get("corpus_sha256", ""),
                "tokenizer_path": ds_meta.get("tokenizer_path", ""),
                "tokenizer_version": ds_meta.get("tokenizer_version", ""),
                "tokenizer_sha256": ds_meta.get("tokenizer_sha256", ""),
                "vocab_size": ds_meta.get("vocab_size", model_config.vocab_size),
                "total_documents": ds_meta.get("total_documents", 0),
                "total_tokens": ds_meta.get("total_tokens", 0),
                "train_tokens": ds_meta.get("train_tokens", 0),
                "validation_tokens": ds_meta.get("validation_tokens", 0),
                "test_tokens": ds_meta.get("test_tokens", 0),
                "train_split": ds_meta.get("train_split", 0.0),
                "dataset_creation_timestamp": ds_meta.get("created_at", ""),
                "dataset_version_hash": ds_meta.get("corpus_sha256", "")[:12] if ds_meta.get("corpus_sha256") else "",
            },

            "training_config": {
                "optimizer": "AdamW",
                "learning_rate": trainer_config.learning_rate,
                "min_learning_rate": trainer_config.min_learning_rate,
                "weight_decay": trainer_config.weight_decay,
                "betas": [0.9, 0.95],
                "epsilon": 1e-8,
                "batch_size": trainer_config.effective_batch_size,
                "micro_batch_size": trainer_config.batch_size,
                "gradient_accumulation_steps": trainer_config.gradient_accumulation_steps,
                "effective_batch_size": trainer_config.effective_batch_size,
                "context_length": model_config.context_length,
                "epochs": trainer_config.epochs,
                "max_steps": trainer_config.max_steps,
                "warmup_steps": trainer_config.warmup_steps,
                "lr_scheduler": "WarmupCosine",
                "gradient_clipping": trainer_config.gradient_clipping,
                "mixed_precision": trainer_config.mixed_precision,
                "seed": trainer_config.seed,
                "checkpoint_frequency": trainer_config.checkpoint_interval,
                "evaluation_frequency": trainer_config.eval_interval,
                "logging_frequency": trainer_config.log_interval,
            },

            "hardware": {
                **hw,
                "training_start_time": self.training_start_timestamp or "",
                "training_end_time": training_end_time,
                "total_training_duration_seconds": duration_seconds,
                "total_training_duration_human": self._format_duration(duration_seconds),
            },

            "training_results": training_results or {},

            "test_evaluation": test_evaluation or {},

            "reproducibility": {
                "git_commit_sha": git_info["commit_sha"],
                "git_dirty": git_info["dirty"],
                "random_seed": trainer_config.seed,
                "resolved_config": resolved_config or {},
                "model_config": model_config.to_dict(),
                "training_config": {
                    "batch_size": trainer_config.batch_size,
                    "gradient_accumulation_steps": trainer_config.gradient_accumulation_steps,
                    "epochs": trainer_config.epochs,
                    "max_steps": trainer_config.max_steps,
                    "learning_rate": trainer_config.learning_rate,
                    "min_learning_rate": trainer_config.min_learning_rate,
                    "weight_decay": trainer_config.weight_decay,
                    "warmup_steps": trainer_config.warmup_steps,
                    "mixed_precision": trainer_config.mixed_precision,
                    "gradient_clipping": trainer_config.gradient_clipping,
                    "seed": trainer_config.seed,
                    "compile_model": trainer_config.compile_model,
                },
                "dataset_hashes": {
                    "corpus_sha256": ds_meta.get("corpus_sha256", ""),
                    "tokenizer_sha256": ds_meta.get("tokenizer_sha256", ""),
                },
            },
        }

        return manifest

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration in seconds to human readable string."""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            mins = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{mins}m {secs}s"
        else:
            hours = int(seconds // 3600)
            mins = int((seconds % 3600) // 60)
            return f"{hours}h {mins}m"

    # ─── Save / Load ─────────────────────────────────────────────────

    def save_manifest(self, manifest: Dict[str, Any]) -> str:
        """
        Atomically save manifest to checkpoints/manifest/model_manifest.json.
        
        Returns:
            Path to saved manifest file.
        """
        manifest_dir = os.path.dirname(self.manifest_path)
        os.makedirs(manifest_dir, exist_ok=True)
        tmp_path = self.manifest_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.manifest_path)
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            raise e

        return self.manifest_path

    @staticmethod
    def load_manifest(manifest_path: str) -> Dict[str, Any]:
        """Load manifest from JSON file."""
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ─── Convenience: Full Pipeline ──────────────────────────────────

    def finish_training(
        self,
        model: nn.Module,
        model_config: ModelConfig,
        trainer_config: TrainerConfig,
        preset_name: Optional[str] = None,
        version_str: Optional[str] = None,
        dataset_dir: str = "data",
        best_train_loss: Optional[float] = None,
        final_train_loss: Optional[float] = None,
        best_eval_loss: Optional[float] = None,
        final_eval_loss: Optional[float] = None,
        best_eval_ppl: Optional[float] = None,
        final_eval_ppl: Optional[float] = None,
        total_steps: int = 0,
        total_tokens_processed: int = 0,
        tokens_per_sec: float = 0.0,
        best_checkpoint_path: str = "",
        final_checkpoint_path: str = "",
        total_duration_seconds: Optional[float] = None,
    ) -> str:
        """
        Build and save the complete manifest after training finishes.

        Returns:
            Path to saved manifest file.
        """
        self.update_peak_memory()

        training_results = {
            "final_train_loss": round(final_train_loss, 4) if final_train_loss is not None else None,
            "best_train_loss": round(best_train_loss, 4) if best_train_loss is not None else None,
            "final_validation_loss": round(final_eval_loss, 4) if final_eval_loss is not None else None,
            "best_validation_loss": round(best_eval_loss, 4) if best_eval_loss is not None and best_eval_loss != float("inf") else None,
            "final_validation_perplexity": round(final_eval_ppl, 4) if final_eval_ppl is not None else None,
            "best_validation_perplexity": round(best_eval_ppl, 4) if best_eval_ppl is not None else None,
            "total_optimization_steps": total_steps,
            "total_tokens_processed": total_tokens_processed,
            "tokens_per_second": round(tokens_per_sec, 1) if tokens_per_sec else 0.0,
            "peak_memory_mb": self.peak_memory_mb,
            "best_checkpoint_path": best_checkpoint_path,
            "final_checkpoint_path": final_checkpoint_path,
        }

        manifest = self.build_manifest(
            model=model,
            model_config=model_config,
            trainer_config=trainer_config,
            preset_name=preset_name,
            version_str=version_str,
            dataset_dir=dataset_dir,
            training_results=training_results,
            total_duration_seconds=total_duration_seconds,
        )

        path = self.save_manifest(manifest)
        print(f"[ManifestGenerator] Saved model manifest to '{path}'")
        return path

    def update_test_evaluation(
        self,
        test_loss: float,
        test_perplexity: float,
        test_token_count: int,
        evaluation_duration_seconds: float,
    ) -> None:
        """
        Update an existing manifest with test evaluation results.
        """
        if not os.path.exists(self.manifest_path):
            print("[ManifestGenerator] No existing manifest found. Skipping test evaluation update.")
            return

        manifest = self.load_manifest(self.manifest_path)
        manifest["test_evaluation"] = {
            "test_loss": round(test_loss, 4),
            "test_perplexity": round(test_perplexity, 4),
            "test_token_count": test_token_count,
            "evaluation_duration_seconds": round(evaluation_duration_seconds, 2),
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save_manifest(manifest)
        print(f"[ManifestGenerator] Updated manifest with test evaluation results.")
