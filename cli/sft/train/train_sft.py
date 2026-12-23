"""
CLI Tool for Stage 2 Supervised Fine-Tuning (SFT) Execution with Multi-GPU DDP Support.
"""

import argparse
import os
import sys
from typing import List, Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    resolve_yaml_path,
    save_resolved_config,
    validate_required_config,
)
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.scheduler_factory import SchedulerFactory
from llm.sft.train.collate import sft_collate_fn
from llm.sft.train.dataset import SFTDataset
from llm.sft.train.packing import PackedSFTDataset
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.checkpoint_manager import CheckpointManager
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
from llm.trainer.logger import TrainerLogger
from llm.trainer.manifest_generator import ManifestGenerator
from llm.trainer.metrics import MetricsTracker
from llm.trainer.trainer import GPTTrainer
from llm.gpt.model import GPTModel


def print_sft_distributed_banner(
    world_size: int,
    rank: int,
    local_rank: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    context_length: int,
    device: torch.device,
) -> None:
    if not is_rank_0():
        return

    global_batch_size = batch_size * world_size * gradient_accumulation_steps
    tokens_per_step = global_batch_size * context_length
    device_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else str(device)

    print()
    print("=" * 80)
    print("      🚀 SFT MULTI-GPU DISTRIBUTED DATA PARALLEL (DDP) ENGINE (Nylon V1)")
    print("=" * 80)
    print(f"  World Size (Total GPUs)  : {world_size}")
    print(f"  Primary Device           : {device_name}")
    print(f"  Per-GPU Micro-Batch Size : {batch_size} sequences")
    print(f"  Gradient Accumulation    : {gradient_accumulation_steps} steps")
    print(f"  Effective Global Batch   : {global_batch_size} sequences ({batch_size} x {world_size} x {gradient_accumulation_steps})")
    print(f"  Context Length           : {context_length}")
    print(f"  Max Tokens / Step        : {tokens_per_step:,} tokens")
    print(f"  Communication Backend    : {'NCCL' if torch.cuda.is_available() else 'GLOO'}")
    print("=" * 80)
    print()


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
    context_length: Optional[int] = None,
    output_dir: str = "checkpoints",
    version: str = "v1_sft",
    seed: int = 42,
    packing: bool = False,
    neftune_alpha: float = 0.0,
    resolved_config: dict = None,
) -> None:
    # 1. Initialize Distributed DDP Process Group if in multi-GPU environment
    is_dist, rank, local_rank, device = init_distributed()

    if is_dist:
        print_sft_distributed_banner(
            world_size=get_world_size(),
            rank=rank,
            local_rank=local_rank,
            batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            context_length=context_length,
            device=device,
        )

    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.seed_all()

    candidate_tok_paths = [tokenizer_path, "models/v2/tokenizer", "models/tokenizer", "models/v1_devto/tokenizer"]
    resolved_tok_path = None
    for tp in candidate_tok_paths:
        if tp and os.path.exists(tp):
            resolved_tok_path = tp
            break

    if not resolved_tok_path:
        raise FileNotFoundError(f"Tokenizer not found in any candidate path: {candidate_tok_paths}")

    if is_rank_0():
        print(f"[TrainSFT] Loading tokenizer from '{resolved_tok_path}'...")
    tokenizer = Tokenizer.load(resolved_tok_path)

    if is_rank_0():
        print(f"[TrainSFT] Loading Stage 1 checkpoint from '{checkpoint_path}'...")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Stage 1 Checkpoint not found: '{checkpoint_path}'")

    raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, dict) and "model_config" in raw_ckpt and raw_ckpt["model_config"]:
        cfg_dict = raw_ckpt["model_config"]
        model_config = ModelConfig.from_dict(cfg_dict) if hasattr(ModelConfig, "from_dict") else ModelConfig(**cfg_dict)
        if context_length is not None:
            model_config.context_length = context_length
        else:
            context_length = getattr(model_config, "context_length", getattr(model_config, "max_seq_len", 4096))
        if is_rank_0():
            print(f"[TrainSFT] Inferred model architecture from Stage 1 checkpoint ({model_config.num_layers}L, {model_config.embedding_dim}D, {model_config.num_heads}H).")
    else:
        fallback_preset = preset_name or "1b"
        if is_rank_0():
            print(f"[TrainSFT] Falling back to preset '{fallback_preset}' (no model_config found in checkpoint).")
        model_config = get_preset(fallback_preset, vocab_size=len(tokenizer.vocab), context_length=context_length)

    if neftune_alpha > 0.0:
        model_config.neftune_alpha = neftune_alpha

    model = GPTModel(model_config)
    if neftune_alpha > 0.0:
        model.embedding_stack.config.neftune_alpha = neftune_alpha
        if is_rank_0():
            print(f"[TrainSFT] NEFTune regularizer active (alpha={neftune_alpha:.1f}).")

    ckpt_manager = CheckpointManager(output_dir=output_dir)
    ckpt_meta = ckpt_manager.load_checkpoint(checkpoint_path, model=model)
    if is_rank_0():
        print(f"[TrainSFT] Successfully loaded model weights from '{checkpoint_path}' (Stage 1 Step: {ckpt_meta.get('step', 0):,}).")

    if is_rank_0():
        print(f"[TrainSFT] Loading SFT training dataset from '{dataset_path}'...")
    train_dataset = SFTDataset(json_or_jsonl_path=dataset_path, tokenizer=tokenizer, max_context_length=context_length)
    if is_rank_0():
        print(f"[TrainSFT] Training dataset loaded: {len(train_dataset):,} conversation samples.")

    if packing:
        if is_rank_0():
            print(f"[TrainSFT] Sequence packing enabled. Packing conversations into {context_length}-token windows with document isolation...")
        train_dataset = PackedSFTDataset(
            train_dataset,
            max_seq_len=context_length,
            pad_token_id=getattr(tokenizer, "pad_token_id", 0) or 0,
            ignore_index=-100,
        )
        if is_rank_0():
            print(f"[TrainSFT] Sequence packing complete: {len(train_dataset):,} packed sequences ready for training.")

    # Multi-GPU Distributed Sharding Sampler
    train_sampler = None
    if is_distributed():
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=True,
            seed=seed,
            drop_last=False,
        )

    dl_num_workers = int((resolved_config or {}).get("num_workers", 4))
    dl_pin_memory = torch.cuda.is_available()
    dl_persistent = dl_num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=sft_collate_fn,
        drop_last=False,
        num_workers=dl_num_workers,
        pin_memory=dl_pin_memory,
        persistent_workers=dl_persistent,
    )

    val_loader = None
    if val_dataset_path and os.path.exists(val_dataset_path):
        if is_rank_0():
            print(f"[TrainSFT] Loading SFT validation dataset from '{val_dataset_path}'...")
        val_dataset = SFTDataset(json_or_jsonl_path=val_dataset_path, tokenizer=tokenizer, max_context_length=context_length)
        if packing:
            val_dataset = PackedSFTDataset(
                val_dataset,
                max_seq_len=context_length,
                pad_token_id=getattr(tokenizer, "pad_token_id", 0) or 0,
                ignore_index=-100,
            )
        
        val_sampler = None
        if is_distributed():
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=False,
                drop_last=False,
            )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            collate_fn=sft_collate_fn,
            drop_last=False,
            num_workers=dl_num_workers,
            pin_memory=dl_pin_memory,
            persistent_workers=dl_persistent,
        )
        if is_rank_0():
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

    if version and is_rank_0():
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

    if is_rank_0():
        print("\n[TrainSFT] Starting Stage 2 Supervised Fine-Tuning Execution...")
    try:
        summary = trainer.train()
        if is_rank_0():
            print("\n[TrainSFT] SFT Training run completed successfully!")
            print(summary)
    finally:
        if is_distributed():
            cleanup_distributed()


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 SFT Execution Tool")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft/sft.yaml", help="Path to SFT YAML config file")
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
    parser.add_argument("--packing", action="store_true", default=None, help="Enable document-isolated sequence packing")
    parser.add_argument("--neftune-alpha", type=float, default=None, help="NEFTune embedding noise scale alpha")

    args = parser.parse_args(args_list)

    cfg_path = resolve_yaml_path(args.config, subfolder="sft")
    yaml_cfg = load_yaml_config(cfg_path)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    # Validate required SFT configuration parameters
    required = ["checkpoint", "dataset", "tokenizer", "batch_size", "learning_rate"]
    try:
        validate_required_config(resolved, required_keys=required, config_path=cfg_path)
    except ConfigurationError as err:
        if is_rank_0():
            print(err)
        return 1

    checkpoint_path = resolved["checkpoint"]
    dataset_path = resolved["dataset"]
    val_dataset_path = resolved.get("val_dataset")
    tokenizer_path = resolved["tokenizer"]
    preset_name = resolved.get("preset")
    epochs = int(resolved.get("epochs", 1))
    max_steps = resolved.get("steps")
    if max_steps is not None:
        max_steps = int(max_steps)
    batch_size = int(resolved["batch_size"])
    ga_steps = int(resolved.get("gradient_accumulation_steps", 8))
    lr = float(resolved["learning_rate"])
    ctx_len = resolved.get("context_length")
    if ctx_len is not None:
        ctx_len = int(ctx_len)
    version = resolved.get("version", "v1_sft")
    output_dir = resolved.get("output_dir", "checkpoints")

    raw_packing = resolved.get("packing", False)
    if isinstance(raw_packing, str):
        packing = raw_packing.lower() in ("true", "1", "yes")
    else:
        packing = bool(raw_packing)
    neftune_alpha = float(resolved.get("neftune_alpha", 0.0))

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
        packing=packing,
        neftune_alpha=neftune_alpha,
        resolved_config=resolved,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
