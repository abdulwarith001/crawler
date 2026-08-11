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
from llm.trainer.trainer import GPTTrainer


def run_training(
    preset_name: str,
    epochs: int,
    batch_size: int,
    context_length: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    dataset_dir: str,
    checkpoint_dir: str = "checkpoints",
    version: str = "v1_calibrated",
    resume_checkpoint: str = None,
    compile_model: bool = False,
    seed: int = 42,
    max_checkpoints_to_keep: int = 2,
    resolved_config: dict = None,
    demo: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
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
    )

    model = GPTModel(model_config)

    train_file = os.path.join(dataset_dir, "train.bin")
    if os.path.exists(train_file):
        print(f"[Dataset] Loading real pre-tokenized corpus dataset from '{dataset_dir}'...")
        dl_config = TrainingConfig(
            batch_size=batch_size,
            context_length=context_length,
            device="auto",
        )
        datamodule = GPTDataModule(dataset_dir=dataset_dir, config=dl_config)
        datamodule.setup()
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader() if os.path.exists(os.path.join(dataset_dir, "validation.bin")) else None
        print(f"[Dataset] Successfully loaded {len(train_loader):,} training batches ({len(train_loader)*batch_size*context_length:,} tokens).")
    elif demo:
        print(f"[Dataset Notice] Explicit demo/synthetic flag set. Generating synthetic dataset for smoke testing...")
        dummy_x = torch.randint(0, model_config.vocab_size, (64, context_length), dtype=torch.long)
        dummy_y = torch.randint(0, model_config.vocab_size, (64, context_length), dtype=torch.long)
        train_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=batch_size, shuffle=True)
        val_loader = None
    else:
        raise FileNotFoundError(
            f"\n❌ [Dataset Error] Production dataset file '{train_file}' was not found!\n"
            f"Please encode your dataset to '{train_file}' before training, "
            f"or pass '--demo' or '--synthetic' flag explicitly for synthetic smoke testing."
        )

    if version:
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

    summary = trainer.train()
    print("\nTraining completed successfully!")
    print(summary)


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Stage 1 Pre-training Execution Entrypoint")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/train.yaml", help="Path to Stage 1 YAML config file")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Preset architecture ('tiny', 'medium', etc.)")
    parser.add_argument("--epochs", "-e", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=None, help="Micro-batch size")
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

    yaml_cfg = load_yaml_config(args.config)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    # Validate required parameters
    required = ["preset", "dataset_dir", "batch_size", "context_length", "learning_rate", "epochs"]
    try:
        validate_required_config(resolved, required_keys=required, config_path=args.config)
    except ConfigurationError as err:
        print(err)
        return 1

    try:
        run_training(
            preset_name=resolved["preset"],
            epochs=int(resolved["epochs"]),
            batch_size=int(resolved["batch_size"]),
            context_length=int(resolved["context_length"]),
            gradient_accumulation_steps=int(resolved.get("gradient_accumulation_steps", 8)),
            learning_rate=float(resolved["learning_rate"]),
            dataset_dir=resolved["dataset_dir"],
            checkpoint_dir=resolved.get("checkpoint_dir", "checkpoints"),
            version=resolved.get("version", "v1_calibrated"),
            resume_checkpoint=resolved.get("resume_checkpoint"),
            compile_model=bool(resolved.get("compile", False)),
            seed=int(resolved.get("seed", 42)),
            resolved_config=resolved,
            demo=args.demo,
        )
    except FileNotFoundError as err:
        print(err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
