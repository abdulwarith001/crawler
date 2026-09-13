#!/usr/bin/env python3
"""
CLI Tool: Stage 4 Verifiable Reasoning Reinforcement Learning (VRRL) Trainer.

Usage:
    PYTHONPATH=. python3 cli/rl/train/train_verifiable_rl.py --config config/yaml/rl/rl.yaml
    PYTHONPATH=. python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/rl/rl.yaml --dry_run
"""

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml

from llm.gpt.model import GPTModel
from llm.config.model_config import ModelConfig
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.distributed import (
    init_distributed,
    cleanup_distributed,
    get_rank,
    get_world_size,
    is_distributed,
    is_rank_0,
)

from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.trainer.trainer import VerifiableRLTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 4: Verifiable Reasoning Reinforcement Learning (VRRL)")
    parser.add_argument("--config", type=str, default="config/yaml/rl/rl.yaml", help="Path to RL YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override starting policy model checkpoint")
    parser.add_argument("--reference_checkpoint", type=str, default=None, help="Override reference model checkpoint")
    parser.add_argument("--dataset_path", type=str, default=None, help="Override path to train_problems.jsonl")
    parser.add_argument("--eval_dataset_path", type=str, default=None, help="Override path to val_problems.jsonl")
    parser.add_argument("--max_steps", type=int, default=None, help="Override maximum steps safety cap")
    parser.add_argument("--lr", "--learning_rate", type=float, dest="learning_rate", default=None, help="Override learning rate")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for updates")
    parser.add_argument("--algorithm", type=str, default=None, choices=["reinforce", "ppo", "grpo"], help="RL algorithm")
    parser.add_argument("--dry_run", action="store_true", help="Run 3 steps of synthetic training for verification")
    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[GPTModel, ModelConfig]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_config" in checkpoint and checkpoint["model_config"] is not None:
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

    cfg: Dict[str, Any] = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    # Override CLI flags
    for k, v in vars(args).items():
        if v is not None:
            if k == "learning_rate":
                cfg.setdefault("training", {})["learning_rate"] = v
            elif k == "max_steps":
                cfg.setdefault("training", {})["max_steps"] = v
            elif k == "batch_size":
                cfg.setdefault("training", {})["batch_size"] = v
            elif k == "algorithm":
                cfg.setdefault("rl", {})["algorithm"] = v
            else:
                cfg[k] = v

    model_cfg = cfg.get("model", {})
    tokenizer_dir = model_cfg.get("tokenizer_dir", "models/v3/tokenizer")
    if not os.path.exists(tokenizer_dir):
        for fallback in ["models/v3/tokenizer", "models/tokenizer"]:
            if os.path.exists(fallback):
                tokenizer_dir = fallback
                break
    tokenizer = Tokenizer.load(tokenizer_dir) if os.path.exists(tokenizer_dir) else Tokenizer()


    starting_ckpt = args.checkpoint or model_cfg.get("checkpoint", "checkpoints/sft/best_checkpoint_medium.pt")
    ref_ckpt = args.reference_checkpoint or model_cfg.get("reference_checkpoint", starting_ckpt)

    if args.dry_run:
        cfg.setdefault("generation", {})
        cfg["generation"]["max_new_tokens"] = 32
        cfg.setdefault("attempts", {})
        cfg["attempts"]["max_attempts"] = 2

    if args.dry_run or not os.path.exists(starting_ckpt):
        if is_rank_0():
            print(f"[VRRL] Initializing baseline model for testing (checkpoint '{starting_ckpt}' not found or dry_run enabled).")
        vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") and tokenizer.vocab else 32768
        model_config = get_preset(
            "small",
            vocab_size=vocab_size,
            context_length=model_cfg.get("context_length", 2048),
        )
        policy_model = GPTModel(model_config).to(device)
        reference_model = GPTModel(model_config).to(device)
        reference_model.load_state_dict(policy_model.state_dict())
    else:
        if is_rank_0():
            print(f"[VRRL] Loading Policy Model from: {starting_ckpt}")
        policy_model, _ = load_model_from_checkpoint(starting_ckpt, device)
        if is_rank_0():
            print(f"[VRRL] Loading Frozen Reference Model from: {ref_ckpt}")
        reference_model, _ = load_model_from_checkpoint(ref_ckpt, device)

    # Load problem dataset
    train_data_path = args.dataset_path or cfg.get("data", {}).get("train_path", "output/rl/train_problems.jsonl")
    eval_data_path = args.eval_dataset_path or cfg.get("data", {}).get("val_path", "output/rl/val_problems.jsonl")

    train_dataset = RLProblemDataset(train_data_path)
    eval_dataset = RLProblemDataset(eval_data_path) if os.path.exists(eval_data_path) else None

    trainer = VerifiableRLTrainer(
        config=cfg,
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        device=device,
    )

    max_steps = 3 if args.dry_run else None
    results = trainer.train(max_steps=max_steps)

    if is_rank_0():
        print("=" * 80)
        print("🎉 STAGE 4 VRRL TRAINING FINISHED!")
        print(f"  Total Steps Completed : {results.get('global_step', 0)}")
        print(f"  First-Attempt Success : {results.get('first_attempt_success_rate', 0.0) * 100:.2f}%")
        print(f"  Eventual Success Rate : {results.get('eventual_success_rate', 0.0) * 100:.2f}%")
        print("=" * 80)

    if is_distributed():
        cleanup_distributed()


if __name__ == "__main__":
    main()
