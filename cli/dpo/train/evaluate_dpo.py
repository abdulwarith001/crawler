#!/usr/bin/env python3
"""
CLI Tool: Evaluate Stage 3 DPO Model on Validation Suite from YAML Config.

Usage:
    PYTHONPATH=. python3 cli/dpo/train/evaluate_dpo.py --config config/yaml/dpo_eval.yaml
"""

import argparse
import json
import os
import sys
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from llm.gpt.model import GPTModel
from llm.config.model_config import ModelConfig
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.dpo.data.dataset import DPODataset, DPODataCollator
from llm.dpo.loss.dpo_loss import DPOLoss
from llm.dpo.eval.evaluator import DPOEvaluator


def load_model(ckpt_path: str, device: torch.device) -> GPTModel:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_config" in checkpoint:
        cfg_dict = checkpoint["model_config"]
        cfg = ModelConfig.from_dict(cfg_dict) if hasattr(ModelConfig, "from_dict") else ModelConfig(**cfg_dict)
    else:
        cfg = get_preset("medium")
    model = GPTModel(cfg).to(device)
    if "model_state_dict" in checkpoint:
        cleaned = {k.replace("module.", ""): v for k, v in checkpoint["model_state_dict"].items()}
        model.load_state_dict(cleaned)
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DPO Policy vs Reference Model")
    parser.add_argument("--config", type=str, default="config/yaml/dpo_eval.yaml", help="Path to DPO evaluation YAML config")
    parser.add_argument("--policy_checkpoint", type=str, default=None, help="Override policy model checkpoint path")
    parser.add_argument("--reference_checkpoint", type=str, default=None, help="Override reference model checkpoint path")
    parser.add_argument("--eval_dataset", type=str, default=None, help="Override evaluation dataset path")
    parser.add_argument("--beta", type=float, default=None, help="Override DPO beta temperature")
    parser.add_argument("--batch_size", type=int, default=None, help="Override evaluation batch size")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    policy_ckpt = args.policy_checkpoint or cfg.get("policy_checkpoint", "checkpoints/dpo/best_checkpoint_medium_dpo.pt")
    ref_ckpt = args.reference_checkpoint or cfg.get("reference_checkpoint", "checkpoints/sft/best_checkpoint_medium.pt")
    eval_data_path = args.eval_dataset or cfg.get("eval_dataset", "data/dpo/val.jsonl")
    beta = args.beta or cfg.get("beta", 0.1)
    batch_size = args.batch_size or cfg.get("batch_size", 4)
    ctx_len = cfg.get("context_length", 2048)
    out_dir = cfg.get("output_dir", "output/dpo/evaluations")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("       📊 STAGE 3 DPO BENCHMARK EVALUATION ENGINE")
    print("=" * 70)
    print(f"  Policy Checkpoint    : {policy_ckpt}")
    print(f"  Reference Checkpoint : {ref_ckpt}")
    print(f"  Evaluation Dataset   : {eval_data_path}")
    print(f"  DPO Beta (β)         : {beta}")
    print(f"  Primary Device       : {device}")
    print("=" * 70)

    if not os.path.exists(policy_ckpt) or not os.path.exists(eval_data_path):
        print(f"[Warning] Policy checkpoint '{policy_ckpt}' or dataset '{eval_data_path}' not found.")
        print("Please train the DPO model or specify valid file paths.")
        return

    policy_model = load_model(policy_ckpt, device)
    ref_model = load_model(ref_ckpt, device)

    tokenizer_dir = cfg.get("tokenizer_dir", "models/tokenizer")
    tokenizer = Tokenizer.load(tokenizer_dir) if os.path.exists(tokenizer_dir) else Tokenizer()

    eval_dataset = DPODataset(eval_data_path, tokenizer=tokenizer, max_seq_len=ctx_len)
    collator = DPODataCollator(max_seq_len=ctx_len)
    loader = torch.utils.data.DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    dpo_loss = DPOLoss(beta=beta, length_normalization=cfg.get("length_normalization", False))
    results = DPOEvaluator.evaluate(
        policy_model=policy_model,
        reference_model=ref_model,
        dataloader=loader,
        loss_fn=dpo_loss,
        device=device,
    )

    print("\n--- Evaluation Results ---")
    for k, v in results.items():
        print(f"  {k:<25}: {v}")
    print("=" * 70)

    results_file = os.path.join(out_dir, "benchmark_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Results] Exported benchmark summary to: {results_file}")


if __name__ == "__main__":
    main()
