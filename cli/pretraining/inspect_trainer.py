#!/usr/bin/env python3
"""
CLI GPT Trainer Inspector & Dry-Run Visualizer tool.

Usage example:
    python inspect_trainer.py --preset tiny --batch-size 4 --context-length 16 --dry-run
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.trainer.benchmark import TrainerBenchmark
from llm.trainer.config import TrainerConfig


def print_trainer_report(
    preset_name: str = "tiny",
    batch_size: int = 4,
    context_length: int = 16,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    epochs: int = 5,
    output_dir: str = "checkpoints",
    dry_run: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    trainer_config = TrainerConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        output_directory=output_dir,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )

    print("\n==================================================")
    print("               GPT TRAINER REPORT                 ")
    print("==================================================")
    print(f"Architecture Preset   : {preset_name}")
    print(f"Vocabulary Size (V)   : {model_config.vocab_size:,}")
    print(f"Context Length (L)    : {context_length}")
    print(f"Embedding Dim (d)     : {model_config.embedding_dim}")
    print(f"Transformer Layers (N): {model_config.num_layers}")
    print("--------------------------------------------------")
    print("             TRAINER CONFIGURATION                ")
    print("--------------------------------------------------")
    print(f"Physical Batch Size   : {batch_size}")
    print(f"Gradient Accum Steps  : {gradient_accumulation_steps}")
    print(f"Effective Batch Size  : {trainer_config.effective_batch_size}")
    print(f"Learning Rate (η)     : {learning_rate}")
    print(f"Weight Decay (λ)      : {weight_decay}")
    print(f"Training Epochs       : {epochs}")
    print(f"Mixed Precision AMP   : {trainer_config.mixed_precision.upper()}")
    print(f"Gradient Clipping Max : {trainer_config.gradient_clipping}")
    print(f"Checkpoint Output Dir : '{output_dir}'")
    print(f"Execution Device      : {device}")
    print("==================================================")

    if dry_run:
        print("\nExecuting Single-Step Dry-Run (Forward -> Loss -> Backward -> Clip -> Step)...")
        bm = TrainerBenchmark.run_dry_run(
            preset_name=preset_name,
            batch_size=batch_size,
            context_length=context_length,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        print("\n==================================================")
        print("            DRY-RUN EXECUTION REPORT              ")
        print("==================================================")
        print(f"Device              : {bm['device']}")
        print(f"Tokens Processed    : {bm['tokens_processed']:,}")
        print(f"Dry-Run Loss Value  : {bm['dry_run_loss']}")
        print(f"Gradient 2-Norm     : {bm['gradient_norm']}")
        print(f"Step Elapsed Time   : {bm['elapsed_seconds']} sec")
        print(f"Tokens / Second     : {bm['tokens_per_second']:,}")
        print(f"Dry-Run Status      : SUCCESS ✓")
        print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Trainer Inspector & Dry-Run Visualizer")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', etc.)")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Micro-batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--gradient-accumulation-steps", "-ga", type=int, default=1, help="Gradient accumulation steps (default: 1)")
    parser.add_argument("--learning-rate", "-lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--epochs", "-e", type=int, default=5, help="Training epochs (default: 5)")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output checkpoint directory")
    parser.add_argument("--dry-run", action="store_true", help="Execute single-step dry run pass")

    args = parser.parse_args(args_list)

    print_trainer_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
