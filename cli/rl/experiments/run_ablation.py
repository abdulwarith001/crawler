#!/usr/bin/env python3
"""
CLI Tool: Run controlled ablation studies for Stage 4 Verifiable Reasoning RL.

Usage:
    PYTHONPATH=. python3 -m cli.rl.experiments.run_ablation --config config/yaml/verifiable_rl.yaml --dry_run
"""

import argparse
import copy
import os
import sys
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.trainer.trainer import VerifiableRLTrainer
from llm.rl.evaluate.evaluator import VRRLEvaluator
from llm.rl.experiments.ablation import AblationRunner


def parse_args():
    parser = argparse.ArgumentParser(description="Run Stage 4 Ablation Studies")
    parser.add_argument("--config", type=str, default="config/yaml/verifiable_rl.yaml", help="Base config")
    parser.add_argument("--dataset_path", type=str, default="data/rl/train_problems.jsonl", help="Dataset path")
    parser.add_argument("--eval_dataset_path", type=str, default="data/rl/test_problems.jsonl", help="Eval dataset")
    parser.add_argument("--max_steps_per_ablation", type=int, default=3, help="Steps per ablation run")
    parser.add_argument("--dry_run", action="store_true", help="Run in dry run mode")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    base_cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}

    tokenizer_dir = base_cfg.get("model", {}).get("tokenizer_dir", "models/tokenizer")
    tokenizer = Tokenizer.load(tokenizer_dir) if os.path.exists(tokenizer_dir) else Tokenizer()
    vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") and tokenizer.vocab else 32768

    train_dataset = RLProblemDataset(args.dataset_path)
    eval_dataset = RLProblemDataset(args.eval_dataset_path)

    if args.dry_run:
        train_dataset = RLProblemDataset(problems=train_dataset.problems[:2])
        eval_dataset = RLProblemDataset(problems=eval_dataset.problems[:1])
        ablations = AblationRunner.DEFAULT_ABLATIONS[:2]
        steps = 1
    else:
        ablations = AblationRunner.DEFAULT_ABLATIONS
        steps = args.max_steps_per_ablation

    print("=" * 80)
    print("🧪 RUNNING STAGE 4 VRRL ABLATION SUITE")
    print(f"  Total Ablations: {len(ablations)}")
    print("=" * 80)

    ablation_results = {}

    for ablation in ablations:
        print(f"\n▶ Running Ablation: {ablation.name}")
        cfg = AblationRunner.apply_overrides(base_cfg, ablation.overrides)
        cfg["run_id"] = f"ablation_{ablation.name}"
        if args.dry_run:
            cfg.setdefault("generation", {})["max_new_tokens"] = 16
            cfg.setdefault("attempts", {})["max_attempts"] = 1

        model_cfg = get_preset("small", vocab_size=vocab_size)
        model = GPTModel(model_cfg).to(device)

        trainer = VerifiableRLTrainer(
            config=cfg,
            policy_model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            device=device,
        )

        train_res = trainer.train(max_steps=steps)

        evaluator = VRRLEvaluator(
            policy_model=model,
            tokenizer=tokenizer,
            device=device,
            max_attempts=1 if args.dry_run else 3,
            max_new_tokens=16 if args.dry_run else 128,
        )
        eval_res = evaluator.evaluate_dataset(eval_dataset)

        ablation_results[ablation.name] = {
            "first_attempt_pass": eval_res.pass_at_1,
            "eventual_pass": eval_res.eventual_pass,
            "avg_attempts": eval_res.average_attempts,
        }
        print(f"  Result: Pass@1 = {eval_res.pass_at_1*100:.1f}%, Eventual = {eval_res.eventual_pass*100:.1f}%")

    print("\n" + "=" * 80)
    print("📊 ABLATION SUMMARY TABLE")
    print("| Ablation Name | Pass@1 | Eventual Pass | Avg Attempts |")
    print("| :--- | :--- | :--- | :--- |")
    for name, res in ablation_results.items():
        print(f"| {name:<18} | {res['first_attempt_pass']*100:6.1f}% | {res['eventual_pass']*100:13.1f}% | {res['avg_attempts']:12.2f} |")
    print("=" * 80)


if __name__ == "__main__":
    main()
