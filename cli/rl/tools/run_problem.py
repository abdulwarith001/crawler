#!/usr/bin/env python3
"""
CLI Tool: Run and verify a single problem with policy reasoning and verifier inspection.

Usage:
    PYTHONPATH=. python3 -m cli.rl.tools.run_problem --checkpoint checkpoints/verifiable_rl/best.pt --problem data/rl/example.json
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.problems.base import Problem
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.policy.policy_wrapper import VerifiableRLPolicy
from llm.rl.trajectory.trajectory import RetryController
from llm.rl.verifiers.math import MathVerifier
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.verifiers.algorithms import AlgorithmVerifier


def parse_args():
    parser = argparse.ArgumentParser(description="Run a single problem through the VRRL reasoning pipeline")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--problem", type=str, required=True, help="Path to problem JSON/JSONL or problem ID")
    parser.add_argument("--tokenizer_dir", type=str, default="models/tokenizer", help="Tokenizer directory")
    parser.add_argument("--max_attempts", type=int, default=3, help="Max retry attempts")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="Max tokens per generation")
    parser.add_argument("--dry_run", action="store_true", help="Run in dry run mode")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if os.path.exists(args.tokenizer_dir):
        tokenizer = Tokenizer.load(args.tokenizer_dir)
    else:
        tokenizer = Tokenizer()

    # Load problem
    if os.path.exists(args.problem):
        dataset = RLProblemDataset(args.problem)
        problem = dataset[0]
    else:
        # Construct synthetic or load by ID from dataset
        problem = Problem(
            id="cli_probe",
            domain="mathematics",
            prompt=args.problem,
            level=1,
            metadata={"ground_truth": "42"},
            verifier_config={"mode": "numeric"},
        )

    # Load model
    if args.checkpoint and os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg_dict = checkpoint.get("model_config")
        config = get_preset("small") if cfg_dict is None else cfg_dict
        model = GPTModel(config).to(device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
    else:
        vocab_size = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") and tokenizer.vocab else 32768
        config = get_preset("small", vocab_size=vocab_size)
        model = GPTModel(config).to(device)

    policy = VerifiableRLPolicy(model=model, tokenizer=tokenizer, device=device)

    verifiers = {
        "mathematics": MathVerifier(),
        "coding": CodingVerifier(),
        "algorithms": AlgorithmVerifier(),
    }
    verifier = verifiers.get(problem.domain, CodingVerifier())
    controller = RetryController(
        max_attempts=args.max_attempts,
        max_new_tokens=args.max_new_tokens,
    )

    print("=" * 80)
    print(f"🧩 EXECUTING PROBLEM: {problem.id} ({problem.domain.upper()} - LEVEL {problem.level})")
    print(f"Prompt: {problem.prompt}")
    print("=" * 80)

    traj = controller.solve_problem(problem, policy, verifier)

    for att in traj.attempts:
        print(f"\n--- ATTEMPT {att.attempt_id} ---")
        print(f"Reasoning:\n{att.reasoning or '(No reasoning generated)'}")
        print(f"Solution:\n{att.solution or '(No solution generated)'}")
        print(f"Verifier Passed: {att.verifier_result.passed}")
        print(f"Verifier Feedback: {att.verifier_result.feedback}")
        print(f"Assigned Reward: {att.reward}")

    print("\n" + "=" * 80)
    print(f"🏁 Final Outcome : {'PASSED' if traj.success else 'FAILED'}")
    print(f"  Total Attempts: {traj.num_attempts}")
    print(f"  Total Reward  : {traj.total_reward}")
    print("=" * 80)


if __name__ == "__main__":
    main()
