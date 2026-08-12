#!/usr/bin/env python3
"""
CLI Model Inspector: reads a checkpoint (.pt) and its manifest, then prints a
comprehensive formatted report of the model's architecture, dataset, training
configuration, hardware, results, and reproducibility metadata.

Auto-discovery order (when --checkpoint is not given):
  1. checkpoints/best_checkpoint_*.pt   (best checkpoint first)
  2. checkpoints/checkpoint_*_step_*.pt (highest step number)
  3. checkpoints/checkpoint_*_final.pt

Usage:
    python inspect_model.py --checkpoint checkpoints/best_checkpoint_tiny.pt
    python inspect_model.py    # auto-discovers best checkpoint
"""

import argparse
import glob
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional

import torch


def auto_discover_checkpoint(checkpoint_dir: str = "checkpoints") -> Optional[str]:
    """
    Auto-discover the best available checkpoint file across version subdirectories.
    
    Priority:
    1. Scan version subdirectories (e.g., checkpoints/v2, checkpoints/v1) sorted by highest version number first.
    2. Inside the target folder: best_checkpoint_*.pt -> highest step -> final -> any .pt
    3. Fallback to base checkpoint_dir if no version subdirectories exist.
    """
    if not os.path.isdir(checkpoint_dir):
        return None

    dirs_to_check = []

    # Find versioned subdirectories: v1, v2, v1_devto, etc.
    version_dirs = []
    for entry in os.listdir(checkpoint_dir):
        full_path = os.path.join(checkpoint_dir, entry)
        if os.path.isdir(full_path):
            match = re.match(r"^v(\d+)(?:_.*)?$", entry, re.IGNORECASE)
            ver_num = int(match.group(1)) if match else 0
            version_dirs.append((ver_num, entry, full_path))

    if version_dirs:
        # Sort by version number descending
        version_dirs.sort(key=lambda x: x[0], reverse=True)
        dirs_to_check.extend([v[2] for v in version_dirs])

    # Add base checkpoint_dir as fallback
    dirs_to_check.append(checkpoint_dir)

    for target_dir in dirs_to_check:
        # 1. Best checkpoints
        best = glob.glob(os.path.join(target_dir, "best_checkpoint_*.pt"))
        if best:
            return sorted(best)[-1]

        # 2. Step checkpoints (highest step number)
        step_pattern = re.compile(r"checkpoint_.*_step_(\d+)\.pt$")
        step_files = []
        for f in os.listdir(target_dir):
            m = step_pattern.match(f)
            if m:
                step_files.append((int(m.group(1)), os.path.join(target_dir, f)))
        if step_files:
            step_files.sort(key=lambda x: x[0], reverse=True)
            return step_files[0][1]

        # 3. Final checkpoints
        final = glob.glob(os.path.join(target_dir, "checkpoint_*_final.pt"))
        if final:
            return sorted(final)[-1]

        # 4. Any .pt file
        any_pt = glob.glob(os.path.join(target_dir, "*.pt"))
        if any_pt:
            return sorted(any_pt)[-1]

    return None


def format_param_count(count: int) -> str:
    """Format parameter count for human readability."""
    if count >= 1_000_000_000:
        return f"{count:,} ({count / 1_000_000_000:.2f}B)"
    elif count >= 1_000_000:
        return f"{count:,} ({count / 1_000_000:.2f}M)"
    elif count >= 1_000:
        return f"{count:,} ({count / 1_000:.2f}K)"
    return f"{count:,}"


def find_manifest(checkpoint_path: str) -> Optional[str]:
    """Find the model_manifest.json associated with a checkpoint."""
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    
    # 1. Check same directory (checkpoints/v1/model_manifest.json)
    manifest_path = os.path.join(ckpt_dir, "model_manifest.json")
    if os.path.exists(manifest_path):
        return manifest_path

    # 2. Check checkpoints/v1/manifest/model_manifest.json (legacy fallback)
    manifest_path = os.path.join(ckpt_dir, "manifest", "model_manifest.json")
    if os.path.exists(manifest_path):
        return manifest_path
    
    return None


def print_section(title: str, emoji: str) -> None:
    """Print a section header."""
    print(f"\n  {emoji} {title}")
    print(f"  {'─' * 56}")


def print_field(label: str, value: Any, indent: int = 5) -> None:
    """Print a key-value field."""
    prefix = " " * indent
    print(f"{prefix}{label:<24}: {value}")


def print_report_from_manifest(manifest: Dict[str, Any], checkpoint_path: str) -> None:
    """Print the full inspection report from a manifest dict."""
    model = manifest.get("model", {})
    dataset = manifest.get("dataset", {})
    training = manifest.get("training_config", {})
    hardware = manifest.get("hardware", {})
    results = manifest.get("training_results", {})
    test_eval = manifest.get("test_evaluation", {})
    repro = manifest.get("reproducibility", {})

    print()
    print("═" * 62)
    print("              MODEL INSPECTION REPORT")
    print("═" * 62)

    # ── Model Architecture ──
    print_section("Model Architecture", "📐")
    print_field("Name", model.get("model_name", "N/A"))
    print_field("Version", model.get("model_version", "N/A"))
    print_field("Preset", model.get("preset_name", "N/A"))
    print_field("Total Parameters", model.get("total_parameters_human", format_param_count(model.get("total_parameters", 0))))
    print_field("Trainable Params", format_param_count(model.get("trainable_parameters", 0)))
    print_field("Non-Trainable", format_param_count(model.get("non_trainable_parameters", 0)))
    print_field("Embedding Params", format_param_count(model.get("total_embedding_parameters", 0)))
    print_field("Vocab Size", f"{model.get('vocab_size', 0):,}")
    print_field("Embedding Dim", model.get("embedding_dim", 0))
    print_field("Transformer Layers", model.get("num_layers", 0))
    print_field("Attention Heads", model.get("num_heads", 0))
    print_field("KV Heads", model.get("num_kv_heads", model.get("num_heads", 0)))
    print_field("Head Dim", model.get("head_dim", 0))
    print_field("MLP Dim", model.get("mlp_dim", 0))
    print_field("Context Length", model.get("context_length", 0))
    print_field("Positional Encoding", model.get("positional_encoding", "N/A"))
    print_field("Normalization", model.get("normalization", "N/A"))
    print_field("Activation", model.get("activation", "N/A"))
    print_field("Attention Impl", model.get("attention_implementation", "N/A"))
    print_field("Dropout", model.get("dropout", 0.0))
    print_field("Weight Tying", "Yes" if model.get("tie_embeddings", False) else "No")

    # ── Dataset ──
    if dataset:
        print_section("Dataset", "📊")
        print_field("Corpus Path", dataset.get("corpus_path", "N/A"))
        print_field("Total Documents", f"{dataset.get('total_documents', 0):,}")
        print_field("Total Tokens", f"{dataset.get('total_tokens', 0):,}")
        train_tok = dataset.get("train_tokens", 0)
        val_tok = dataset.get("validation_tokens", 0)
        test_tok = dataset.get("test_tokens", 0)
        if train_tok:
            print_field("Train Tokens", f"{train_tok:,}")
        if val_tok:
            print_field("Validation Tokens", f"{val_tok:,}")
        if test_tok:
            print_field("Test Tokens", f"{test_tok:,}")
        if dataset.get("tokenizer_path"):
            print_field("Tokenizer", dataset.get("tokenizer_path"))
        if dataset.get("tokenizer_version"):
            print_field("Tokenizer Version", dataset.get("tokenizer_version"))
        if dataset.get("corpus_sha256"):
            print_field("Corpus SHA256", dataset.get("corpus_sha256")[:16] + "...")

    # ── Training Configuration ──
    if training:
        print_section("Training Configuration", "⚙️")
        print_field("Optimizer", training.get("optimizer", "N/A"))
        print_field("Learning Rate", f"{training.get('learning_rate', 0):.2e}")
        print_field("Min Learning Rate", f"{training.get('min_learning_rate', 0):.2e}")
        print_field("Weight Decay", training.get("weight_decay", 0))
        print_field("Betas", training.get("betas", [0.9, 0.95]))
        micro = training.get("micro_batch_size", training.get("batch_size", 0))
        accum = training.get("gradient_accumulation_steps", 1)
        eff = training.get("effective_batch_size", micro * accum)
        print_field("Batch Size", f"{micro} (micro) × {accum} (accum) = {eff} (effective)")
        print_field("Context Length", training.get("context_length", 0))
        print_field("Epochs", training.get("epochs", 0))
        if training.get("max_steps"):
            print_field("Max Steps", training.get("max_steps"))
        print_field("Warmup Steps", training.get("warmup_steps", 0))
        print_field("LR Scheduler", training.get("lr_scheduler", "N/A"))
        print_field("Gradient Clipping", training.get("gradient_clipping", 0))
        print_field("Mixed Precision", training.get("mixed_precision", "no"))
        print_field("Seed", training.get("seed", 42))

    # ── Hardware ──
    if hardware:
        print_section("Hardware & Runtime", "🖥️")
        print_field("Device", hardware.get("device", "N/A"))
        if hardware.get("gpu_name"):
            print_field("GPU", hardware.get("gpu_name"))
        print_field("Num Devices", hardware.get("num_devices", 0))
        if hardware.get("available_memory_gb"):
            print_field("GPU Memory", f"{hardware.get('available_memory_gb')} GB")
        print_field("PyTorch", hardware.get("pytorch_version", "N/A"))
        print_field("Python", hardware.get("python_version", "N/A"))
        if hardware.get("cuda_version"):
            print_field("CUDA", hardware.get("cuda_version"))
        if hardware.get("training_start_time"):
            print_field("Training Start", hardware.get("training_start_time"))
        if hardware.get("training_end_time"):
            print_field("Training End", hardware.get("training_end_time"))
        if hardware.get("total_training_duration_human"):
            print_field("Duration", hardware.get("total_training_duration_human"))

    # ── Training Results ──
    if results:
        print_section("Training Results", "📈")
        if results.get("best_train_loss") is not None:
            print_field("Best Train Loss", results.get("best_train_loss"))
        if results.get("final_train_loss") is not None:
            print_field("Final Train Loss", results.get("final_train_loss"))
        if results.get("best_validation_loss") is not None:
            print_field("Best Val Loss", results.get("best_validation_loss"))
        if results.get("final_validation_loss") is not None:
            print_field("Final Val Loss", results.get("final_validation_loss"))
        if results.get("best_validation_perplexity") is not None:
            print_field("Best Val PPL", results.get("best_validation_perplexity"))
        print_field("Total Steps", f"{results.get('total_optimization_steps', 0):,}")
        print_field("Tokens Processed", f"{results.get('total_tokens_processed', 0):,}")
        if results.get("tokens_per_second"):
            print_field("Tokens/sec", f"{results.get('tokens_per_second'):,.1f}")
        if results.get("peak_memory_mb"):
            print_field("Peak Memory", f"{results.get('peak_memory_mb')} MB")
        if results.get("best_checkpoint_path"):
            print_field("Best Checkpoint", results.get("best_checkpoint_path"))

    # ── Test Evaluation ──
    if test_eval:
        print_section("Test Evaluation", "🧪")
        if test_eval.get("test_loss") is not None:
            print_field("Test Loss", test_eval.get("test_loss"))
        if test_eval.get("test_perplexity") is not None:
            print_field("Test Perplexity", test_eval.get("test_perplexity"))
        if test_eval.get("test_token_count"):
            print_field("Test Tokens", f"{test_eval.get('test_token_count'):,}")
        if test_eval.get("evaluation_duration_seconds"):
            print_field("Eval Duration", f"{test_eval.get('evaluation_duration_seconds')}s")

    # ── Reproducibility ──
    if repro:
        print_section("Reproducibility", "🔒")
        print_field("Git Commit", repro.get("git_commit_sha", "N/A"))
        print_field("Git Dirty", "Yes" if repro.get("git_dirty", False) else "No")
        print_field("Seed", repro.get("random_seed", 42))
        if repro.get("dataset_hashes", {}).get("corpus_sha256"):
            print_field("Corpus Hash", repro["dataset_hashes"]["corpus_sha256"][:16] + "...")
        if repro.get("dataset_hashes", {}).get("tokenizer_sha256"):
            print_field("Tokenizer Hash", repro["dataset_hashes"]["tokenizer_sha256"][:16] + "...")

    print()
    print("═" * 62)
    print(f"  Checkpoint: {checkpoint_path}")
    manifest_path = find_manifest(checkpoint_path)
    if manifest_path:
        print(f"  Manifest  : {manifest_path}")
    print("═" * 62)
    print()


def print_report_from_checkpoint(checkpoint_path: str) -> None:
    """
    Fallback: build a minimal report from the embedded model_config in the checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_config_dict = checkpoint.get("model_config")
    model_version = checkpoint.get("model_version", "unknown")
    step = checkpoint.get("step", 0)
    epoch = checkpoint.get("epoch", 0)
    best_loss = checkpoint.get("best_loss", float("inf"))

    # Count parameters from state_dict
    state_dict = checkpoint.get("model_state_dict", {})
    total_params = sum(v.numel() for v in state_dict.values())

    print()
    print("═" * 62)
    print("         MODEL INSPECTION REPORT (from checkpoint)")
    print("═" * 62)

    print_section("Checkpoint Info", "📦")
    print_field("Checkpoint", checkpoint_path)
    print_field("Model Version", model_version)
    print_field("Step", step)
    print_field("Epoch", epoch)
    print_field("Best Loss", round(best_loss, 4) if best_loss != float("inf") else "N/A")
    if best_loss != float("inf"):
        print_field("Best Perplexity", round(math.exp(best_loss), 2))
    print_field("Total Parameters", format_param_count(total_params))

    if model_config_dict:
        print_section("Model Architecture (embedded)", "📐")
        for key, val in model_config_dict.items():
            label = key.replace("_", " ").title()
            print_field(label, val)
    else:
        print("\n  ⚠️  No model_config embedded in this checkpoint.")
        print("     This checkpoint was saved before the manifest system was added.")

    print()
    print("═" * 62)
    print()


def main(args_list=None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a trained GPT model checkpoint and print a formatted report.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str, default=None,
        help="Path to checkpoint .pt file. Auto-discovers best checkpoint if omitted.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str, default="checkpoints",
        help="Directory to search for checkpoints (default: checkpoints)",
    )
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Print raw manifest JSON instead of formatted report",
    )

    args = parser.parse_args(args_list)

    # Resolve checkpoint path
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        checkpoint_path = auto_discover_checkpoint(args.checkpoint_dir)
        if not checkpoint_path:
            print("❌ No checkpoint found. Provide --checkpoint or ensure checkpoints/ directory exists.")
            return 1

    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint file not found: '{checkpoint_path}'")
        return 1

    print(f"[Inspector] Loading checkpoint: {checkpoint_path}")

    # Try to find manifest
    manifest_path = find_manifest(checkpoint_path)

    if manifest_path:
        print(f"[Inspector] Found manifest: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if args.json:
            print(json.dumps(manifest, indent=2))
        else:
            print_report_from_manifest(manifest, checkpoint_path)
    else:
        print("[Inspector] No manifest found. Reading embedded config from checkpoint...")
        if args.json:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            fallback = {
                "model_config": checkpoint.get("model_config"),
                "model_version": checkpoint.get("model_version"),
                "step": checkpoint.get("step"),
                "epoch": checkpoint.get("epoch"),
                "best_loss": checkpoint.get("best_loss"),
            }
            print(json.dumps(fallback, indent=2, default=str))
        else:
            print_report_from_checkpoint(checkpoint_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
