#!/usr/bin/env python3
"""
CLI GPT Training Execution Entrypoint supporting real binary datasets and synthetic datasets.

Usage example:
    python train.py --preset tiny --epochs 5 --batch-size 16 --context-length 512 --dataset-dir data
"""

import argparse
import os
import sys
from typing import List

import torch
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import get_preset
from llm.dataloader.config import TrainingConfig
from llm.dataloader.datamodule import GPTDataModule
from llm.gpt.model import GPTModel
from llm.trainer.config import TrainerConfig
from llm.trainer.trainer import GPTTrainer


def run_training(
    preset_name: str = "tiny",
    epochs: int = 5,
    batch_size: int = 4,
    context_length: int = 512,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 3e-4,
    dataset_dir: str = "data",
    checkpoint_dir: str = "checkpoints",
    version: str = None,
    resume_checkpoint: str = None,
    compile_model: bool = False,
    seed: int = 42,
    max_checkpoints_to_keep: int = 2,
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
    else:
        print(f"[Dataset Warning] Real dataset path '{dataset_dir}' not found. Using synthetic dummy dataset for demo.")
        dummy_x = torch.randint(0, model_config.vocab_size, (64, context_length), dtype=torch.long)
        dummy_y = torch.randint(0, model_config.vocab_size, (64, context_length), dtype=torch.long)
        train_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=batch_size, shuffle=True)
        val_loader = None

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
    parser = argparse.ArgumentParser(description="CLI GPT Training Execution Entrypoint")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', etc.)")
    parser.add_argument("--epochs", "-e", type=int, default=5, help="Training epochs (default: 5)")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Micro-batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=512, help="Context length (default: 512)")
    parser.add_argument("--gradient-accumulation-steps", "-ga", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", "-lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--dataset-dir", "-d", type=str, default="data", help="Dataset directory containing train.bin")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Output base checkpoint directory")
    parser.add_argument("--version", "-v", type=str, default=None, help="Target model version directory name (e.g. v1, v2). Auto-incremented if omitted.")
    parser.add_argument("--resume", "--resume-checkpoint", dest="resume", type=str, default=None, help="Checkpoint path to resume training")
    parser.add_argument("--compile", action="store_true", help="Compile model with torch.compile")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--max-checkpoints", type=int, default=2, help="Maximum periodic step checkpoints to keep (default: 2)")

    args = parser.parse_args(args_list)

    run_training(
        preset_name=args.preset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        context_length=args.context_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        dataset_dir=args.dataset_dir,
        checkpoint_dir=args.checkpoint_dir,
        version=args.version,
        resume_checkpoint=args.resume,
        compile_model=args.compile,
        seed=args.seed,
        max_checkpoints_to_keep=args.max_checkpoints,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
