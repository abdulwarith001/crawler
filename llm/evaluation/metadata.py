"""
Metadata extractor module for model, checkpoint, tokenizer, environment, and evaluation parameters.
"""

import hashlib
import os
import platform
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import torch


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA-256 hash checksum of a file."""
    if not os.path.exists(filepath):
        return ""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_checkpoint_step(checkpoint_path: str, checkpoint_data: Optional[Dict[str, Any]] = None) -> Tuple[int, str]:
    """
    Determine checkpoint step.
    
    Resolution order:
    1. Checkpoint dictionary 'step' field
    2. Filename regex pattern matching 'step_(\\d+)'
    3. Fallback to 0 with 'unknown' status
    """
    if checkpoint_data and isinstance(checkpoint_data, dict) and "step" in checkpoint_data:
        try:
            return int(checkpoint_data["step"]), "metadata"
        except (ValueError, TypeError):
            pass

    filename = os.path.basename(checkpoint_path)
    match = re.search(r"step_(\d+)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1)), "filename"

    return 0, "unknown"


def count_model_parameters(model: torch.nn.Module) -> int:
    """Compute total parameter count of a PyTorch model."""
    try:
        return sum(p.numel() for p in model.parameters())
    except Exception:
        return 0


def collect_evaluation_metadata(
    checkpoint_path: str,
    checkpoint_data: Optional[Dict[str, Any]],
    model: torch.nn.Module,
    tokenizer_path: str,
    tokenizer: Any,
    prompt_file_path: str,
    eval_params: Dict[str, Any],
    started_at: str,
    completed_at: str,
    duration_seconds: float,
) -> Dict[str, Any]:
    """
    Assemble complete metadata dictionary for evaluation artifact generation.
    """
    step, step_source = extract_checkpoint_step(checkpoint_path, checkpoint_data)
    ckpt_size = os.path.getsize(checkpoint_path) if os.path.exists(checkpoint_path) else 0
    ckpt_sha256 = compute_file_sha256(checkpoint_path)

    best_loss = checkpoint_data.get("best_loss") if isinstance(checkpoint_data, dict) else None
    train_loss = checkpoint_data.get("train_loss") if isinstance(checkpoint_data, dict) else None
    val_loss = checkpoint_data.get("val_loss") if isinstance(checkpoint_data, dict) else None
    epoch = checkpoint_data.get("epoch") if isinstance(checkpoint_data, dict) else None
    learning_rate = checkpoint_data.get("learning_rate") if isinstance(checkpoint_data, dict) else None

    # Model architecture metadata
    model_config = getattr(model, "model_config", None)
    vocab_size = getattr(model_config, "vocab_size", len(getattr(tokenizer, "vocab", [])))
    context_length = getattr(model_config, "context_length", 1024)
    preset = getattr(model_config, "preset_name", "unknown")
    if preset == "unknown" and hasattr(model_config, "__dict__"):
        preset = model_config.__dict__.get("preset", "unknown")

    arch_details = {}
    if model_config and hasattr(model_config, "__dict__"):
        for k, v in model_config.__dict__.items():
            if isinstance(v, (int, float, str, bool, type(None))):
                arch_details[k] = v

    # Tokenizer metadata
    tokenizer_sha256 = ""
    tokenizer_json = os.path.join(tokenizer_path, "tokenizer.json")
    if os.path.exists(tokenizer_json):
        tokenizer_sha256 = compute_file_sha256(tokenizer_json)

    tokenizer_meta = {}
    if hasattr(tokenizer, "stats") and isinstance(tokenizer.stats, dict):
        tokenizer_meta = tokenizer.stats

    # Prompt file metadata
    prompt_file_sha256 = compute_file_sha256(prompt_file_path) if prompt_file_path else ""

    return {
        "evaluation_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": checkpoint_path,
            "filename": os.path.basename(checkpoint_path),
            "step": step,
            "step_source": step_source,
            "file_size_bytes": ckpt_size,
            "sha256": ckpt_sha256,
            "best_loss": float(best_loss) if best_loss is not None else None,
            "train_loss": float(train_loss) if train_loss is not None else None,
            "val_loss": float(val_loss) if val_loss is not None else None,
            "epoch": int(epoch) if epoch is not None else None,
            "learning_rate": float(learning_rate) if learning_rate is not None else None,
        },
        "model": {
            "preset": preset,
            "vocab_size": vocab_size,
            "context_length": context_length,
            "parameter_count": count_model_parameters(model),
            "architecture": arch_details,
        },
        "tokenizer": {
            "path": tokenizer_path,
            "vocab_size": len(getattr(tokenizer, "vocab", [])),
            "metadata": tokenizer_meta,
            "sha256": tokenizer_sha256,
        },
        "evaluation": {
            "prompt_file": prompt_file_path,
            "prompt_file_sha256": prompt_file_sha256,
            "prompt_count": eval_params.get("prompt_count", 0),
            "max_new_tokens": eval_params.get("max_new_tokens", 100),
            "temperature": eval_params.get("temperature", 0.7),
            "top_k": eval_params.get("top_k", 50),
            "top_p": eval_params.get("top_p", 0.9),
            "repetition_penalty": eval_params.get("repetition_penalty", 1.2),
            "top_candidates": eval_params.get("top_candidates", 10),
            "seed": eval_params.get("seed", None),
            "device": str(eval_params.get("device", "cpu")),
            "dtype": str(next(model.parameters()).dtype) if list(model.parameters()) else "unknown",
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": round(duration_seconds, 4),
        },
        "software": {
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "platform": platform.platform(),
        },
    }
