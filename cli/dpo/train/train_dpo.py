#!/usr/bin/env python3
"""
CLI Tool: Distributed Stage 3 DPO Training Engine.

Usage:
    PYTHONPATH=. python3 cli/dpo/train/train_dpo.py --config config/yaml/dpo.yaml
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONPATH=. torchrun --nproc_per_node=2 -m cli.dpo.train.train_dpo --config config/yaml/dpo.yaml
"""

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import yaml

from llm.gpt.model import GPTModel
from llm.config.model_config import ModelConfig
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.dpo.data.dataset import DPODataset
from llm.dpo.train.trainer import DPOTrainer
from llm.trainer.distributed import (
    init_distributed,
    cleanup_distributed,
    get_rank,
    get_world_size,
    is_distributed,
    is_rank_0,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 3: Direct Preference Optimization (DPO)")
    parser.add_argument("--config", type=str, default="config/yaml/dpo/dpo.yaml", help="Path to DPO YAML config")
    parser.add_argument("--starting_checkpoint", type=str, default=None, help="Override starting SFT checkpoint")
    parser.add_argument("--reference_checkpoint", type=str, default=None, help="Override reference model checkpoint")
    parser.add_argument("--dataset_path", type=str, default=None, help="Override path to train.jsonl")
    parser.add_argument("--eval_dataset_path", type=str, default=None, help="Override path to val.jsonl")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--max_steps", type=int, default=None, help="Override maximum steps safety cap")
    parser.add_argument("--beta", type=float, default=None, help="Override DPO temperature beta")
    parser.add_argument("--lr", "--learning_rate", type=float, dest="learning_rate", default=None, help="Override learning rate")
    parser.add_argument("--batch_size", "--micro_batch_size", type=int, dest="micro_batch_size", default=None, help="Per-GPU micro batch size")
    parser.add_argument("--grad_accum", "--gradient_accumulation_steps", type=int, dest="gradient_accumulation_steps", default=None)
    parser.add_argument("--dry_run", action="store_true", help="Run 5 steps of synthetic training for verification")
    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[GPTModel, ModelConfig]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_config" in checkpoint:
        cfg_dict = checkpoint["model_config"]
        config = ModelConfig.from_dict(cfg_dict) if hasattr(ModelConfig, "from_dict") else ModelConfig(**cfg_dict)
    else:
        config = get_preset("medium")

    model = GPTModel(config).to(device)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        cleaned_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(cleaned_state)
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)

    return model, config


def main():
    args = parse_args()

    init_distributed()
    world_size = get_world_size() if is_distributed() else 1
    rank = get_rank() if is_distributed() else 0

    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    from llm.config.yaml_config import resolve_yaml_path
    cfg_path = resolve_yaml_path(args.config, subfolder="dpo")

    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    for k, v in vars(args).items():
        if v is not None:
            cfg[k] = v

    config_obj = SimpleNamespace(**cfg)

    tokenizer_dir = getattr(config_obj, "tokenizer_dir", "models/tokenizer")
    candidate_tok_paths = [tokenizer_dir, "models/tokenizer", "models/v2/tokenizer"]
    resolved_tok = None
    for tp in candidate_tok_paths:
        if tp and os.path.exists(tp):
            resolved_tok = tp
            break

    if resolved_tok:
        if is_rank_0():
            print(f"[DPO] Loading Tokenizer from: {resolved_tok}")
        tokenizer = Tokenizer.load(resolved_tok)
    else:
        raise FileNotFoundError(f"[DPO] Tokenizer not found in candidate paths: {candidate_tok_paths}")

    starting_ckpt = getattr(config_obj, "starting_checkpoint", "checkpoints/rl/best.pt")
    ref_ckpt = getattr(config_obj, "reference_checkpoint", starting_ckpt)

    if args.dry_run or not os.path.exists(starting_ckpt):
        fallback_preset = "tiny" if args.dry_run else "1b"
        if is_rank_0():
            print(f"[DPO] Initializing {fallback_preset} baseline model for testing (checkpoint '{starting_ckpt}' not found or dry_run enabled).")
        model_config = get_preset(
            fallback_preset,
            vocab_size=len(tokenizer.vocab),
            context_length=getattr(config_obj, "context_length", 4096),
        )
        policy_model = GPTModel(model_config).to(device)
        reference_model = GPTModel(model_config).to(device)
        reference_model.load_state_dict(policy_model.state_dict())
    else:
        if is_rank_0():
            print(f"[DPO] Loading Starting SFT Policy Checkpoint from: {starting_ckpt}")
        policy_model, _ = load_model_from_checkpoint(starting_ckpt, device)
        if is_rank_0():
            print(f"[DPO] Loading Frozen Reference Model from: {ref_ckpt}")
        reference_model, _ = load_model_from_checkpoint(ref_ckpt, device)

    data_path = getattr(config_obj, "dataset_path", "output/dpo/train.jsonl")
    eval_data_path = getattr(config_obj, "eval_dataset_path", "output/dpo/val.jsonl")

    if args.dry_run or not os.path.exists(data_path):
        if not os.path.exists(data_path) and not args.dry_run:
            raise FileNotFoundError(
                f"[DPO] Dataset not found at '{data_path}'. "
                f"Please build the dataset first using: python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo/dpo_data.yaml"
            )
        from llm.dpo.data.pipeline import DPODataPipeline
        from llm.dpo.data.adapters import NylonIdentityDPOAdapter, NylonSafetyDPOAdapter
        if is_rank_0():
            print("[DPO Dry-Run] Generating verification preference dataset from local adapters...")
        pipeline = DPODataPipeline(output_dir=os.path.dirname(data_path) or "output/dpo")
        pipeline.add_source(NylonIdentityDPOAdapter(), pillar="safety", max_quota=25)
        pipeline.add_source(NylonSafetyDPOAdapter(), pillar="safety", max_quota=25)
        pipeline.run(max_pairs=50)

    model_ctx_len = getattr(
        config_obj,
        "context_length",
        getattr(policy_model.config, "context_length", getattr(policy_model.config, "max_seq_len", 4096)),
    )

    train_dataset = DPODataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_seq_len=model_ctx_len,
    )

    eval_dataset = None
    if eval_data_path and os.path.exists(eval_data_path):
        eval_dataset = DPODataset(
            data_path=eval_data_path,
            tokenizer=tokenizer,
            max_seq_len=model_ctx_len,
        )

    trainer = DPOTrainer(
        config=config_obj,
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        device=device,
    )

    results = trainer.train()

    if is_rank_0():
        print("=" * 80)
        print("🎉 STAGE 3: DIRECT PREFERENCE OPTIMIZATION (DPO) COMPLETE!")
        print(f"  Total Steps Completed : {results.get('global_step', 0)}")
        print(f"  Best Validation Loss  : {results.get('best_eval_loss', 0.0)}")
        print("=" * 80)

    if is_distributed():
        cleanup_distributed()


if __name__ == "__main__":
    main()
