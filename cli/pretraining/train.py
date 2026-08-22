#!/usr/bin/env python3
"""
CLI GPT Stage 1 Training Entrypoint with Automatic YAML Configuration Loading & Strict Validation.

Usage:
    # Production Stage 1 training (requires real dataset at dataset_dir/train.bin):
    PYTHONPATH=. python3 cli/train.py

    # Smoke testing / demo mode with synthetic data:
    PYTHONPATH=. python3 cli/train.py --demo
"""

import argparse
import os
import sys

# Ensure repository root is on sys.path for torchrun multi-process worker processes
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from typing import List

import torch
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import get_preset
from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    save_resolved_config,
    validate_required_config,
)
from llm.dataloader.config import TrainingConfig
from llm.dataloader.datamodule import GPTDataModule
from llm.gpt.model import GPTModel
from llm.trainer.config import TrainerConfig
from llm.trainer.distributed import (
    cleanup_distributed,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed,
    is_distributed,
    is_rank_0,
)
from llm.trainer.trainer import GPTTrainer


def print_distributed_banner(
    world_size: int,
    rank: int,
    local_rank: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    global_batch_size: int,
    context_length: int,
    device: torch.device,
) -> None:
    """Print clean distributed execution banner on Rank 0."""
    if not is_rank_0():
        return

    tokens_per_step = global_batch_size * context_length
    tokens_per_micro = batch_size * context_length
    shard_pct = round(100.0 / world_size, 2)

    device_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else str(device)

    print()
    print("=" * 80)
    print("           🚀 MULTI-GPU DISTRIBUTED DATA PARALLEL (DDP) ENGINE")
    print("=" * 80)
    print(f"  World Size (Total Ranks) : {world_size}")
    print(f"  Primary Device           : {device_name}")
    print(f"  Per-GPU Micro-Batch Size : {batch_size} sequences ({tokens_per_micro:,} tokens)")
    print(f"  Gradient Accumulation    : {gradient_accumulation_steps} steps")
    print(f"  Effective Global Batch   : {global_batch_size} sequences ({batch_size} x {world_size} x {gradient_accumulation_steps})")
    print(f"  Context Length           : {context_length}")
    print(f"  Tokens / Optimizer Step  : {tokens_per_step:,} tokens")
    print(f"  Dataset Sharding         : {shard_pct}% per GPU (Non-overlapping, zero RAM duplicate)")
    print(f"  Communication Backend    : {'NCCL' if torch.cuda.is_available() else 'GLOO'}")
    print("=" * 80)
    print()


def run_training(
    preset_name: str,
    epochs: int,
    batch_size: int,
    context_length: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    dataset_dir: str,
    checkpoint_dir: str = "checkpoints",
    version: str = "v2",
    resume_checkpoint: str = None,
    compile_model: bool = False,
    seed: int = 42,
    max_checkpoints_to_keep: int = 2,
    resolved_config: dict = None,
    demo: bool = False,
    global_batch_size: int = None,
    tokenizer_path: str = None,
    vocab_size: int = None,
    num_workers: int = 0,
) -> None:
    # 1. Initialize Distributed Environment (torchrun or single-GPU)
    is_dist, rank, world_size, device = init_distributed()

    # 2. Strict Integer Batch Size Invariant Resolution
    if global_batch_size is not None:
        denom = batch_size * world_size
        if batch_size * world_size > global_batch_size:
            raise ConfigurationError(
                f"\n❌ [Batch Size Error] Per-GPU batch_size ({batch_size}) * world_size ({world_size}) = {denom} "
                f"exceeds global_batch_size ({global_batch_size}). Cannot maintain invariant without reducing batch_size."
            )
        if global_batch_size % denom != 0:
            raise ConfigurationError(
                f"\n❌ [Batch Size Error] global_batch_size ({global_batch_size}) must be evenly divisible by "
                f"batch_size * world_size ({denom})."
            )
        gradient_accumulation_steps = global_batch_size // denom
    else:
        global_batch_size = batch_size * world_size * gradient_accumulation_steps

    print_distributed_banner(
        world_size=world_size,
        rank=rank,
        local_rank=get_local_rank(),
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        global_batch_size=global_batch_size,
        context_length=context_length,
        device=device,
    )

    # 3. Resolve exact vocab_size from tokenizer metadata / vocab
    if vocab_size is None and tokenizer_path and os.path.exists(tokenizer_path):
        import json
        vocab_file = os.path.join(tokenizer_path, "vocab.json")
        meta_file = os.path.join(tokenizer_path, "metadata.json")
        if os.path.exists(vocab_file):
            try:
                with open(vocab_file, "r") as f:
                    vocab_size = len(json.load(f))
            except Exception:
                pass
        elif os.path.exists(meta_file):
            try:
                with open(meta_file, "r") as f:
                    vocab_size = json.load(f).get("vocab_size")
            except Exception:
                pass
    if vocab_size is None:
        vocab_size = 32768

    model_config = get_preset(preset_name, vocab_size=vocab_size, context_length=context_length)
    
    cfg_log_interval = int(resolved_config.get("log_interval", 10)) if resolved_config else 10
    cfg_eval_interval = int(resolved_config.get("eval_interval", 500)) if resolved_config else 500
    cfg_ckpt_interval = int(resolved_config.get("checkpoint_interval", 1000)) if resolved_config else 1000

    trainer_config = TrainerConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs=epochs,
        learning_rate=learning_rate,
        output_directory=checkpoint_dir,
        version=version,
        resume_checkpoint=resume_checkpoint,
        compile_model=compile_model,
        seed=seed,
        max_checkpoints_to_keep=max_checkpoints_to_keep,
        log_interval=cfg_log_interval,
        eval_interval=cfg_eval_interval,
        checkpoint_interval=cfg_ckpt_interval,
    )

    model = GPTModel(model_config)

    train_file = os.path.join(dataset_dir, "train.bin")
    if os.path.exists(train_file):
        if is_rank_0():
            print(f"[Dataset] Loading memory-mapped pre-tokenized corpus from '{dataset_dir}' (Shared Page Cache)...")
        dl_config = TrainingConfig(
            batch_size=batch_size,
            context_length=context_length,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
            device="auto",
            seed=seed,
        )
        datamodule = GPTDataModule(dataset_dir=dataset_dir, config=dl_config)
        datamodule.setup()
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader() if os.path.exists(os.path.join(dataset_dir, "validation.bin")) else None
        if is_rank_0():
            print(f"[Dataset] Loaded {len(train_loader):,} local batches per rank ({len(train_loader)*world_size*batch_size*context_length:,} total tokens globally).")
    elif demo:
        if is_rank_0():
            print(f"[Dataset Notice] Explicit demo/synthetic flag set. Generating synthetic dataset for smoke testing...")
        dummy_x = torch.randint(0, model_config.vocab_size, (128, context_length), dtype=torch.long)
        dummy_y = torch.randint(0, model_config.vocab_size, (128, context_length), dtype=torch.long)
        train_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=batch_size, shuffle=True)
        val_loader = None
    else:
        raise FileNotFoundError(
            f"\n❌ [Dataset Error] Production dataset file '{train_file}' was not found!\n"
            f"Please encode your dataset to '{train_file}' before training, "
            f"or pass '--demo' or '--synthetic' flag explicitly for synthetic smoke testing."
        )

    if version and is_rank_0():
        run_dir = os.path.join(checkpoint_dir, version)
        save_resolved_config(resolved_config or {}, os.path.join(run_dir, "resolved_config.yaml"))

    trainer = GPTTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        config=trainer_config,
        model_config=model_config,
        preset_name=preset_name,
        dataset_dir=dataset_dir,
    )

    try:
        summary = trainer.train()
        if is_rank_0():
            if summary.get("interrupted"):
                ckpt = summary.get("checkpoint_path") or summary.get("emergency_checkpoint_path")
                print("\n" + "=" * 62)
                print("[Trainer] Training interrupted safely.")
                print(f"[Trainer] Emergency checkpoint saved at step {summary.get('global_step')}: '{ckpt}'")
                print("[Trainer] Distributed cleanup complete.")
                print("[Trainer] Resume with:")
                print(f"  PYTHONPATH=. torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/train.yaml --resume {ckpt}")
                print("=" * 62)
            else:
                print("\n" + "=" * 62)
                print("[Trainer] Training completed successfully!")
                print(f"[Trainer] Final model checkpoint: '{summary.get('checkpoint_path')}'")
                print("=" * 62)
        return summary
    finally:
        cleanup_distributed()


def main(args_list=None) -> int:
    """CLI entrypoint for Stage 1 pre-training."""
    # 0. Auto-spawn under DDP torchrun if multiple GPUs detected and not already launched
    if "WORLD_SIZE" not in os.environ and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        from torch.distributed.run import main as torchrun_main
        raw_args = sys.argv[1:] if args_list is None else args_list
        torchrun_args = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={torch.cuda.device_count()}",
            os.path.abspath(__file__),
        ] + raw_args
        sys.argv = torchrun_args
        try:
            torchrun_main()
            return 0
        except KeyboardInterrupt:
            return 0
        except Exception as e:
            if "SignalException" in type(e).__name__ or "signal: 2" in str(e):
                return 0
            raise e

    parser = argparse.ArgumentParser(
        description="Stage 1 Pre-training CLI for GPT Foundation Models (Single-GPU & Multi-GPU DDP)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/train.yaml", help="Path to Stage 1 YAML config file")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Preset architecture ('tiny', 'medium', etc.)")
    parser.add_argument("--epochs", "-e", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=None, help="Per-GPU micro-batch size")
    parser.add_argument("--global-batch-size", "-gb", type=int, default=None, help="Global batch size across all GPUs")
    parser.add_argument("--context-length", "-l", type=int, default=None, help="Context length")
    parser.add_argument("--gradient-accumulation-steps", "-ga", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", "-lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--dataset-dir", "-d", type=str, default=None, help="Dataset directory containing train.bin")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Output base checkpoint directory")
    parser.add_argument("--version", "-v", type=str, default=None, help="Run version directory name")
    parser.add_argument("--resume", "--resume-checkpoint", type=str, dest="resume_checkpoint", default=None, help="Path to checkpoint file to resume training from")
    parser.add_argument("--compile", action="store_true", default=None, help="Enable torch.compile()")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--demo", "--synthetic", action="store_true", default=False, help="Enable synthetic dataset mode for smoke testing")

    args = parser.parse_args(args_list)

    # 1. Load base YAML config
    config_dict = load_yaml_config(args.config) if os.path.exists(args.config) else {}

    # 2. Merge CLI overrides
    merged_config = merge_cli_args(config_dict, args, parser=parser, raw_args=args_list)

    # 3. Validate required config keys
    required = ["preset", "dataset_dir", "batch_size", "context_length", "learning_rate", "epochs"]
    try:
        validate_required_config(merged_config, required_keys=required, config_path=args.config)
    except ConfigurationError as err:
        print(err)
        return 1

    # 4. Launch Training
    try:
        run_training(
            preset_name=merged_config.get("preset", "medium"),
            epochs=int(merged_config.get("epochs", 1)),
            batch_size=int(merged_config.get("batch_size", 2)),
            global_batch_size=int(merged_config["global_batch_size"]) if "global_batch_size" in merged_config and merged_config["global_batch_size"] is not None else None,
            context_length=int(merged_config.get("context_length", 2048)),
            gradient_accumulation_steps=int(merged_config.get("gradient_accumulation_steps", 8)),
            learning_rate=float(merged_config.get("learning_rate", 5e-5)),
            dataset_dir=merged_config.get("dataset_dir", "data/v2"),
            checkpoint_dir=merged_config.get("checkpoint_dir", "checkpoints"),
            version=merged_config.get("version", "v2"),
            resume_checkpoint=merged_config.get("resume_checkpoint"),
            compile_model=bool(merged_config.get("compile", False)),
            seed=int(merged_config.get("seed", 42)),
            max_checkpoints_to_keep=int(merged_config.get("max_checkpoints", 2)),
            resolved_config=merged_config,
            demo=args.demo,
            tokenizer_path=merged_config.get("tokenizer_path"),
            vocab_size=int(merged_config["vocab_size"]) if "vocab_size" in merged_config and merged_config["vocab_size"] is not None else None,
            num_workers=int(merged_config.get("num_workers", 0)),
        )
    except Exception as err:
        print(f"\n❌ [Training Execution Error] {err}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
