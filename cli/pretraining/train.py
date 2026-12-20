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
import glob
import hashlib
import json
import os
import sys
import time

# Ensure repository root is on sys.path for torchrun multi-process worker processes
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from typing import List, Optional

import numpy as np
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
from llm.dataset.sharded_dataset import ShardedGPTDataset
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
    weights_only: bool = False,
    compile_model: bool = False,
    seed: int = 42,
    max_checkpoints_to_keep: int = 2,
    resolved_config: dict = None,
    demo: bool = False,
    global_batch_size: int = None,
    tokenizer_path: str = None,
    vocab_size: int = None,
    num_workers: int = 0,
    log_interval: int = None,
    eval_interval: int = None,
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

    # 3. Resolve exact vocab_size and canonical Model Architecture from Preset
    if vocab_size is None and tokenizer_path and os.path.exists(tokenizer_path):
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
        vocab_size = int(resolved_config.get("vocab_size", 65536)) if resolved_config else 65536

    # Preset is the single source of truth for model architecture
    model_config = get_preset(preset_name, vocab_size=vocab_size, context_length=context_length)
    
    cfg_log_interval = int(log_interval if log_interval is not None else (resolved_config.get("log_interval", 10) if resolved_config else 10))
    cfg_eval_interval = int(eval_interval if eval_interval is not None else (resolved_config.get("eval_interval", 500) if resolved_config else 500))
    cfg_ckpt_interval = int(resolved_config.get("checkpoint_interval", 1000)) if resolved_config else 1000
    z_loss_weight = float(resolved_config.get("z_loss_weight", 1e-4)) if resolved_config else 1e-4
    use_fsdp = bool(resolved_config.get("use_fsdp", False)) if resolved_config else False
    act_ckpt = bool(resolved_config.get("activation_checkpointing", False)) if resolved_config else False
    scheduler_type = str(resolved_config.get("scheduler", "wsd")) if resolved_config else "wsd"

    # Step budget calculation with ceiling to ensure token target is fully met
    calculated_max_steps = None
    if resolved_config and "max_steps" in resolved_config and resolved_config["max_steps"] is not None:
        calculated_max_steps = int(resolved_config["max_steps"])
    elif resolved_config and "target_tokens" in resolved_config:
        import math
        tokens_per_opt_step = batch_size * world_size * gradient_accumulation_steps * context_length
        calculated_max_steps = math.ceil(int(resolved_config["target_tokens"]) / max(1, tokens_per_opt_step))

    # Automated Latest Checkpoint Detection & Auto-Resume
    if resume_checkpoint and str(resume_checkpoint).lower() in ("none", "false", "fresh", "scratch", "null"):
        resume_checkpoint = None
        if is_rank_0():
            print("\n[Resume Notice] Explicit fresh start requested ('scratch'/'none'). Auto-resume bypassed.\n")
    elif not resume_checkpoint or str(resume_checkpoint).lower() in ("auto", "latest", "true"):
        from llm.trainer.checkpoint_manager import CheckpointManager
        detected_ckpt, detected_step = CheckpointManager.find_latest_checkpoint(
            checkpoint_dir,
            version=version,
            expected_world_size=world_size,
        )
        if detected_ckpt and detected_step > 0:
            resume_checkpoint = detected_ckpt
            if is_rank_0():
                print(f"\n[Auto-Resume] 🔍 Discovered latest valid checkpoint in '{checkpoint_dir}':")
                print(f"              • File       : {os.path.basename(detected_ckpt)}")
                print(f"              • Step       : {detected_step:,}")
                print(f"              • World Size : {world_size}")
                print(f"[Auto-Resume] 🚀 Automatically resuming training from Step {detected_step:,}!\n")
    else:
        if is_rank_0():
            mode_str = " (Weights-Only Transfer)" if weights_only else ""
            print(f"\n[Resume Notice] Explicit checkpoint specified: '{resume_checkpoint}'{mode_str}.\n")

    trainer_config = TrainerConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs=epochs,
        max_steps=calculated_max_steps,
        learning_rate=learning_rate,
        min_learning_rate=float(resolved_config.get("min_learning_rate", 3e-5)) if resolved_config else 3e-5,
        weight_decay=float(resolved_config.get("weight_decay", 0.1)) if resolved_config else 0.1,
        warmup_steps=int(resolved_config.get("warmup_steps", 1500)) if resolved_config else 1500,
        mixed_precision=str(resolved_config.get("mixed_precision", "no")).lower() if resolved_config else "no",
        output_directory=checkpoint_dir,
        version=version,
        resume_checkpoint=resume_checkpoint,
        weights_only=weights_only,
        compile_model=compile_model,
        seed=seed,
        max_checkpoints_to_keep=max_checkpoints_to_keep,
        log_interval=cfg_log_interval,
        eval_interval=cfg_eval_interval,
        checkpoint_interval=cfg_ckpt_interval,
    )

    target_device = (
        device
        if isinstance(device, torch.device)
        else torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
    )

    # Direct device instantiation in FP32 master weights (BF16 compute handled by AMP autocast)
    if target_device.type == "cuda":
        with torch.device(target_device):
            model = GPTModel(model_config)
    else:
        model = GPTModel(model_config)

    # Apply Activation Checkpointing if enabled
    if act_ckpt:
        from llm.trainer.distributed import apply_activation_checkpointing_to_model
        apply_activation_checkpointing_to_model(model)
        if is_rank_0():
            print("[Optimization] Activation Checkpointing enabled for all GPTTransformerBlocks.")

    # Wrap in FSDP if requested and running in distributed CUDA mode
    if is_dist and use_fsdp and target_device.type == "cuda":
        from llm.trainer.distributed import wrap_distributed_model
        model = wrap_distributed_model(
            model=model,
            device=target_device,
            use_fsdp=True,
            mixed_precision=str(resolved_config.get("mixed_precision", "bf16")),
            activation_checkpointing=act_ckpt,
        )
        if is_rank_0():
            print("[Distributed] FSDP (Fully Sharded Data Parallel / ZeRO-3) wrapping applied.")

    # 4. Resolve Dataset (Sharded Shards or single train.bin)
    train_file = os.path.join(dataset_dir, "train.bin")
    shards = glob.glob(os.path.join(dataset_dir, "**", "*.bin"), recursive=True)

    # Gracefully wait if background sharder is actively generating its first batch of shards
    if not shards and not os.path.exists(train_file) and not demo:
        tmp_files = glob.glob(os.path.join(dataset_dir, "**", "*.tmp"), recursive=True)
        if tmp_files:
            if is_rank_0():
                print(f"[Dataset Notice] Active streaming sharder detected. Waiting for first finalized shard in '{dataset_dir}'...")
            for _ in range(30):
                time.sleep(2.0)
                shards = glob.glob(os.path.join(dataset_dir, "**", "*.bin"), recursive=True)
                if shards:
                    break

    if shards and not os.path.isfile(dataset_dir):
        # Default dtype to uint16 if vocab <= 65536
        cfg_dtype = resolved_config.get("dtype") if resolved_config else None
        if cfg_dtype == "uint16" or (cfg_dtype is None and vocab_size <= 65536):
            shard_dtype = np.uint16
        else:
            shard_dtype = np.uint32

        if is_rank_0():
            print(f"[Dataset] Loading high-throughput zero-copy sharded stream ({shard_dtype.__name__}) from '{dataset_dir}' ({len(shards)} shards)...")
        manifest_file = resolved_config.get("manifest_path") if (resolved_config and resolved_config.get("manifest_path")) else os.path.join(dataset_dir, "corpus_manifest.json")
        if os.path.exists(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    m_data = json.load(f)
                avail_tokens = m_data.get("total_tokens", 0)
                target_tokens = int(resolved_config.get("target_tokens", 1_000_000_000_000)) if resolved_config else 1_000_000_000_000
                min_tokens = int(resolved_config.get("min_tokens_required", 500_000_000_000)) if resolved_config else 500_000_000_000
                status = "✅ SUFFICIENT" if avail_tokens >= min_tokens else f"⚠️ INSUFFICIENT (< {min_tokens:,} tokens)"
                if is_rank_0():
                    print(f"  • Available Tokens : {avail_tokens:,}")
                    print(f"  • Target Corpus    : {target_tokens:,}")
                    print(f"  • Dataset Status   : {status}")
                
                tok_info = m_data.get("tokenizer", {})
                if tok_info.get("dtype") == "uint16":
                    shard_dtype = np.uint16
                elif tok_info.get("dtype") == "uint32":
                    shard_dtype = np.uint32
            except Exception:
                pass

        # Check if dataset_dir contains multi-domain subdirectories
        domain_subdirs = [d for d in sorted(os.listdir(dataset_dir)) if os.path.isdir(os.path.join(dataset_dir, d))]
        domain_train_map = {}
        domain_val_map = {}

        for d in domain_subdirs:
            # Check for structured train/ and val/ subdirectories
            train_bins = sorted(glob.glob(os.path.join(dataset_dir, d, "train", "*.bin")))
            if not train_bins:
                # Fallback to direct folder shards
                train_bins = sorted(glob.glob(os.path.join(dataset_dir, d, "*.bin")))
            if train_bins:
                domain_train_map[d] = train_bins

            val_bins = sorted(glob.glob(os.path.join(dataset_dir, d, "val", "*.bin")))
            if val_bins:
                domain_val_map[d] = val_bins

        # Compute exact usable training tokens per domain from binary shard file sizes
        bytes_per_token = 2 if shard_dtype == np.uint16 else 4
        seq_step = context_length + 1
        domain_usable_tokens = {}
        domain_usable_samples = {}
        for d_name, d_bin_list in domain_train_map.items():
            d_toks = 0
            d_samples = 0
            for b_path in d_bin_list:
                try:
                    b_size = os.path.getsize(b_path)
                    toks_in_file = b_size // bytes_per_token
                    samples_in_file = toks_in_file // seq_step
                    d_samples += samples_in_file
                    d_toks += samples_in_file * context_length
                except OSError:
                    pass
            domain_usable_tokens[d_name] = d_toks
            domain_usable_samples[d_name] = d_samples

        total_usable_tokens = sum(domain_usable_tokens.values())
        total_usable_samples = sum(domain_usable_samples.values())
        custom_weights = resolved_config.get("domain_weights", {}) if resolved_config else {}

        if len(domain_train_map) > 1:
            from llm.dataset.data_mixer import WeightedDataMixer
            train_sources = {}
            for d_name, d_bin_list in domain_train_map.items():
                if custom_weights and d_name in custom_weights:
                    d_weight = float(custom_weights[d_name])
                else:
                    # Auto-proportional weighting derived strictly from usable tokens on disk
                    d_weight = domain_usable_tokens[d_name] / max(1, total_usable_tokens)

                domain_seed_offset = int(hashlib.sha256(d_name.encode("utf-8")).hexdigest()[:8], 16) % 1000
                sub_ds = ShardedGPTDataset(
                    shard_paths=d_bin_list,
                    context_length=context_length,
                    dtype=shard_dtype,
                    rank=rank,
                    world_size=world_size,
                    seed=seed + domain_seed_offset,
                    infinite=False,
                )
                train_sources[d_name] = (sub_ds, float(d_weight))

            allow_replay = bool(resolved_config.get("allow_replay", False)) if resolved_config else False
            rank_usable_samples = sum(len(ds) for ds, _ in train_sources.values())
            sharded_ds = WeightedDataMixer(
                sources=train_sources,
                seed=seed,
                deterministic_quota=True,
                allow_replay=allow_replay,
                total_samples=rank_usable_samples,
            )
            if is_rank_0():
                print(f"\n[Dataset] Dynamic Multi-Domain WeightedDataMixer initialized across {len(domain_train_map)} domains (TRAIN):")
                print(f"  {'Domain':<14} | {'Shards':>8} | {'Usable Tokens':>16} | {'Samples':>10} | {'Mix Quota':>10}")
                print(f"  {'-'*14}-+-{'-'*8}-+-{'-'*16}-+-{'-'*10}-+-{'-'*10}")
                for d_name, dist_pct in sharded_ds.mixture_distribution.items():
                    print(f"  {d_name.upper():<14} | {len(domain_train_map[d_name]):>8,} | {domain_usable_tokens.get(d_name, 0):>16,} | {domain_usable_samples.get(d_name, 0):>10,} | {dist_pct*100:>9.2f}%")
                print(f"  {'-'*14}-+-{'-'*8}-+-{'-'*16}-+-{'-'*10}-+-{'-'*10}")
                print(f"  {'TOTAL':<14} | {sum(len(v) for v in domain_train_map.values()):>8,} | {total_usable_tokens:>16,} | {total_usable_samples:>10,} | 100.00%\n")
        else:
            sharded_ds = ShardedGPTDataset(
                shard_paths=shards,
                context_length=context_length,
                dtype=shard_dtype,
                rank=rank,
                world_size=world_size,
                seed=seed,
                infinite=True,
            )
        train_loader = DataLoader(sharded_ds, batch_size=batch_size, num_workers=0)

        # Build Validation DataLoader if validation shards are detected
        val_loader = None
        if domain_val_map:
            from llm.dataset.data_mixer import WeightedDataMixer
            val_sources = {}
            for d_name, d_bin_list in domain_val_map.items():
                if custom_weights and d_name in custom_weights:
                    d_weight = float(custom_weights[d_name])
                else:
                    d_weight = 1.0 / max(1, len(domain_val_map))
                sub_val_ds = ShardedGPTDataset(
                    shard_paths=d_bin_list,
                    context_length=context_length,
                    dtype=shard_dtype,
                    rank=rank,
                    world_size=world_size,
                    seed=seed + 999,
                    infinite=False,
                )
                val_sources[d_name] = (sub_val_ds, float(d_weight))
            val_mixer = WeightedDataMixer(sources=val_sources, seed=seed + 999)
            val_loader = DataLoader(val_mixer, batch_size=batch_size, num_workers=0)
            if is_rank_0():
                total_val_shards = sum(len(v) for v in domain_val_map.values())
                print(f"[Dataset] Held-Out Validation Loader active across {len(domain_val_map)} domains ({total_val_shards} shards) [✔]")
        elif not demo:
            if is_rank_0():
                print(f"[Dataset] Live Streaming Notice: Validation shards are actively accumulating; training will proceed and enable periodic evaluation as val shards finalize.")
            val_loader = None
    elif os.path.exists(train_file):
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
            f"\n❌ [Dataset Error] Production dataset file or shards not found in '{dataset_dir}'!\n"
            f"Please encode shards into '{dataset_dir}' before training, "
            f"or pass '--demo' or '--synthetic' flag explicitly for synthetic smoke testing."
        )

    if is_rank_0():
        param_est = model_config.estimate_parameters()
        tokens_per_opt_step = batch_size * world_size * gradient_accumulation_steps * context_length
        print()
        print("=" * 80)
        print("           🚀 NYLON PRE-TRAINING ENGINE (STAGE 1 & 2 RUNTIME)")
        print("=" * 80)
        print(f"  Preset Architecture      : {preset_name.upper()} ({model_config.num_layers}L, {model_config.embedding_dim}D, {model_config.num_heads}H, {model_config.num_kv_heads}KV)")
        print(f"  Canonical Parameters     : {param_est.get('all_layers_total', 0):,} non-embed / {param_est.get('total_parameters', 0):,} total")
        print(f"  Sequence / Vocab Bounds  : {context_length:,} tokens | {vocab_size:,} vocab")
        print(f"  Effective Global Batch   : {global_batch_size:,} sequences ({tokens_per_opt_step:,} tokens/step)")
        print(f"  Training Steps Target    : {calculated_max_steps:,} steps ({resolved_config.get('target_tokens', 0):,} tokens target)")
        print(f"  Learning Rate & Schedule : {learning_rate} (min: {resolved_config.get('min_learning_rate', 3e-5)}) | {scheduler_type.upper()}")
        print(f"  Precision Mode           : {resolved_config.get('mixed_precision', 'no').upper()}")
        transfer_desc = "WEIGHTS_ONLY (Specialist Anneal Step 0)" if weights_only else ("FULL_RESUME" if resume_checkpoint else "SCRATCH")
        print(f"  Transfer / Resume Mode   : {transfer_desc}")
        print("=" * 80)
        print()

    if version and is_rank_0():
        import hashlib
        run_dir = os.path.join(checkpoint_dir, version)
        os.makedirs(run_dir, exist_ok=True)
        save_resolved_config(resolved_config or {}, os.path.join(run_dir, "resolved_config.yaml"))
        config_str = json.dumps(resolved_config or {}, sort_keys=True)
        arch_str = json.dumps(model_config.to_dict(), sort_keys=True)
        fingerprint = {
            "config_sha256": hashlib.sha256(config_str.encode("utf-8")).hexdigest(),
            "architecture_sha256": hashlib.sha256(arch_str.encode("utf-8")).hexdigest(),
            "preset": preset_name,
            "weights_only": weights_only,
            "target_tokens": resolved_config.get("target_tokens") if resolved_config else None,
            "max_steps": calculated_max_steps,
        }
        with open(os.path.join(run_dir, "runtime_fingerprint.json"), "w", encoding="utf-8") as fp:
            json.dump(fingerprint, fp, indent=2)

    # Loss function with Z-Loss and Label Smoothing regularization
    # Pretraining datasets (ShardedGPTDataset & SampleGenerator) already shift (x=chunk[:-1], y=chunk[1:])
    from llm.loss import GPTCrossEntropyLoss
    label_smoothing = float(resolved_config.get("label_smoothing", 0.0)) if resolved_config else 0.0
    loss_fn = GPTCrossEntropyLoss(
        z_loss_weight=z_loss_weight,
        label_smoothing=label_smoothing,
        shift_labels=False,
    )

    # Optimizer and WSD / Cosine Scheduler
    from llm.optimizer.adamw import GPTAdamW
    from llm.scheduler import SchedulerFactory
    optimizer = GPTAdamW(
        model=model,
        learning_rate=learning_rate,
        weight_decay=float(resolved_config.get("weight_decay", 0.1)) if resolved_config else 0.1,
    )
    scheduler = SchedulerFactory.create(
        optimizer=optimizer,
        strategy=scheduler_type,
        max_learning_rate=learning_rate,
        min_learning_rate=float(resolved_config.get("min_learning_rate", learning_rate * 0.1)) if resolved_config else learning_rate * 0.1,
        warmup_steps=int(resolved_config.get("warmup_steps", 2000)) if resolved_config else 2000,
        decay_ratio=float(resolved_config.get("decay_ratio", 0.15)) if resolved_config else 0.15,
        total_training_steps=calculated_max_steps or 100000,
    )

    trainer = GPTTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        config=trainer_config,
        model_config=model_config,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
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
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/stage1/train.yaml", help="Path to Stage 1 YAML config file")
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
    parser.add_argument("--weights-only", action="store_true", default=None, help="Load weights only without restoring optimizer/scheduler/step (Specialist Annealing)")
    parser.add_argument("--compile", action="store_true", default=None, help="Enable torch.compile()")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--log-interval", type=int, default=None, help="Logging step frequency")
    parser.add_argument("--eval-interval", type=int, default=None, help="Evaluation step frequency")
    parser.add_argument("--demo", "--synthetic", action="store_true", default=False, help="Enable synthetic dataset mode for smoke testing")

    args = parser.parse_args(args_list)

    config_path = args.config
    if not os.path.exists(config_path) and os.path.exists("config/yaml/train.yaml"):
        config_path = "config/yaml/train.yaml"

    # 1. Load base YAML config
    config_dict = load_yaml_config(config_path) if os.path.exists(config_path) else {}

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
            weights_only=bool(merged_config.get("weights_only", False)),
            compile_model=bool(merged_config.get("compile", False)),
            seed=int(merged_config.get("seed", 42)),
            max_checkpoints_to_keep=int(merged_config.get("max_checkpoints", 2)),
            resolved_config=merged_config,
            demo=args.demo,
            tokenizer_path=merged_config.get("tokenizer_path"),
            vocab_size=int(merged_config["vocab_size"]) if "vocab_size" in merged_config and merged_config["vocab_size"] is not None else None,
            num_workers=int(merged_config.get("num_workers", 0)),
            log_interval=int(merged_config["log_interval"]) if "log_interval" in merged_config and merged_config["log_interval"] is not None else None,
            eval_interval=int(merged_config["eval_interval"]) if "eval_interval" in merged_config and merged_config["eval_interval"] is not None else None,
        )
    except Exception as err:
        print(f"\n❌ [Training Execution Error] {err}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
