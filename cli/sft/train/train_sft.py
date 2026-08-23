"""
CLI Tool for Stage 2 Supervised Fine-Tuning (SFT) Execution with Automatic YAML Loading & Validation.
"""

import argparse
import os
import sys
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

from llm.config.defaults import get_preset
from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    save_resolved_config,
    validate_required_config,
)
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.scheduler_factory import SchedulerFactory
from llm.sft.dataset import SFTDataset
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig
from llm.trainer.logger import TrainerLogger
from llm.trainer.manifest_generator import ManifestGenerator
from llm.trainer.metrics import MetricsTracker
from llm.trainer.trainer import GPTTrainer
from llm.gpt.model import GPTModel


def sft_collate_fn(batch: List[dict]) -> dict:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    batch_inp = []
    batch_lbl = []
    batch_attn = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        inp = torch.cat([item["input_ids"], torch.full((pad_len,), 0, dtype=torch.long)])
        lbl = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        attn = torch.cat([item["attention_mask"], torch.full((pad_len,), 0, dtype=torch.long)])

        batch_inp.append(inp)
        batch_lbl.append(lbl)
        batch_attn.append(attn)

    return {
        "input_ids": torch.stack(batch_inp),
        "labels": torch.stack(batch_lbl),
        "attention_mask": torch.stack(batch_attn),
    }


def run_sft_training(
    checkpoint_path: str,
    dataset_path: str,
    val_dataset_path: Optional[str] = None,
    tokenizer_path: str = "models/v1/tokenizer",
    preset_name: str = "medium",
    epochs: int = 1,
    max_steps: Optional[int] = None,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-5,
    context_length: int = 1024,
    output_dir: str = "checkpoints",
    version: str = "v1_sft",
    seed: int = 42,
    resolved_config: dict = None,
) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.seed_all()

    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    print(f"[TrainSFT] Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    print(f"[TrainSFT] Loading Stage 1 checkpoint from '{checkpoint_path}'...")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Stage 1 Checkpoint not found: '{checkpoint_path}'")

    model_config = get_preset(preset_name, vocab_size=len(tokenizer.vocab), context_length=context_length)
    model = GPTModel(model_config)

    ckpt_manager = CheckpointManager(output_dir=output_dir)
    ckpt_meta = ckpt_manager.load_checkpoint(checkpoint_path, model=model)
    print(f"[TrainSFT] Successfully loaded model weights from '{checkpoint_path}' (Stage 1 Step: {ckpt_meta.get('step', 0):,}).")

    print(f"[TrainSFT] Loading SFT training dataset from '{dataset_path}'...")
    train_dataset = SFTDataset(json_or_jsonl_path=dataset_path, tokenizer=tokenizer, max_context_length=context_length)
    print(f"[TrainSFT] Training dataset loaded: {len(train_dataset):,} conversation samples.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=sft_collate_fn,
        drop_last=False,
    )

    val_loader = None
    if val_dataset_path and os.path.exists(val_dataset_path):
        print(f"[TrainSFT] Loading SFT validation dataset from '{val_dataset_path}'...")
        val_dataset = SFTDataset(json_or_jsonl_path=val_dataset_path, tokenizer=tokenizer, max_context_length=context_length)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=sft_collate_fn,
            drop_last=False,
        )
        print(f"[TrainSFT] Validation dataset loaded: {len(val_dataset):,} conversation samples.")

    cfg = resolved_config or {}
    eval_interval = int(cfg.get("eval_interval", 500))
    checkpoint_interval = int(cfg.get("checkpoint_interval", 1000))
    min_lr = float(cfg.get("min_learning_rate", 4e-6))
    w_decay = float(cfg.get("weight_decay", 0.1))
    w_steps = int(cfg.get("warmup_steps", 50))
    max_ckpts = int(cfg.get("max_checkpoints_to_keep", 2))
    log_int = int(cfg.get("log_interval", 10))
    grad_clip = float(cfg.get("gradient_clipping", 1.0))

    trainer_config = TrainerConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs=epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        min_learning_rate=min_lr,
        weight_decay=w_decay,
        warmup_steps=w_steps,
        eval_interval=eval_interval,
        checkpoint_interval=checkpoint_interval,
        max_checkpoints_to_keep=max_ckpts,
        log_interval=log_int,
        gradient_clipping=grad_clip,
        output_directory=output_dir,
        version=version,
        seed=seed,
    )

    loss_fn = GPTCrossEntropyLoss(config=model_config, ignore_index=-100, shift_labels=True)

    if version:
        run_dir = os.path.join(output_dir, version)
        save_resolved_config(resolved_config or {}, os.path.join(run_dir, "resolved_config.yaml"))

    trainer = GPTTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        config=trainer_config,
        model_config=model_config,
        loss_fn=loss_fn,
        preset_name=preset_name,
    )

    assert trainer.loss_fn.config.shift_labels is True, "SFT Trainer initialization error: loss_fn.config.shift_labels must be True!"

    print("\n[TrainSFT] Starting Stage 2 Supervised Fine-Tuning Execution...")
    summary = trainer.train()
    print("\n[TrainSFT] SFT Training run completed successfully!")
    print(summary)


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 SFT Execution Tool")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft.yaml", help="Path to SFT YAML config file")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="Stage 1 Checkpoint path")
    parser.add_argument("--dataset", "-d", type=str, default=None, help="Path to SFT JSON/JSONL training dataset")
    parser.add_argument("--val-dataset", type=str, default=None, help="Path to SFT JSON/JSONL validation dataset")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Model preset architecture")
    parser.add_argument("--epochs", "-e", type=int, default=None, help="SFT Epochs")
    parser.add_argument("--steps", type=int, default=None, help="Max optimizer steps override")
    parser.add_argument("--batch-size", "-b", type=int, default=None, help="Micro-batch size")
    parser.add_argument("--gradient-accumulation-steps", "-ga", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", "-lr", type=float, default=None, help="SFT Learning rate")
    parser.add_argument("--context-length", "-l", type=int, default=None, help="Context length")
    parser.add_argument("--version", "-v", type=str, default=None, help="Target model version directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output base checkpoint directory")

    args = parser.parse_args(args_list)

    yaml_cfg = load_yaml_config(args.config)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    # Validate required SFT configuration parameters
    required = ["checkpoint", "dataset", "tokenizer", "preset", "batch_size", "learning_rate", "context_length"]
    try:
        validate_required_config(resolved, required_keys=required, config_path=args.config)
    except ConfigurationError as err:
        print(err)
        return 1

    checkpoint_path = resolved["checkpoint"]
    dataset_path = resolved["dataset"]
    val_dataset_path = resolved.get("val_dataset")
    tokenizer_path = resolved["tokenizer"]
    preset_name = resolved["preset"]
    epochs = int(resolved.get("epochs", 1))
    max_steps = resolved.get("steps")
    if max_steps is not None:
        max_steps = int(max_steps)
    batch_size = int(resolved["batch_size"])
    ga_steps = int(resolved.get("gradient_accumulation_steps", 8))
    lr = float(resolved["learning_rate"])
    ctx_len = int(resolved["context_length"])
    version = resolved.get("version", "v1_sft")
    output_dir = resolved.get("output_dir", "checkpoints")

    run_sft_training(
        checkpoint_path=checkpoint_path,
        dataset_path=dataset_path,
        val_dataset_path=val_dataset_path,
        tokenizer_path=tokenizer_path,
        preset_name=preset_name,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=ga_steps,
        learning_rate=lr,
        context_length=ctx_len,
        output_dir=output_dir,
        version=version,
        resolved_config=resolved,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
