#!/usr/bin/env python3
"""
CLI entrypoint for running automated GPT model evaluation suite over prompt benchmarks.

Usage:
    PYTHONPATH=. python3 evaluate_model.py \
        --checkpoint checkpoints/v1/checkpoint_medium_step_4000.pt \
        --tokenizer models/v1/tokenizer \
        --prompts evaluation-config/prompts.json \
        --output evaluations/v1
"""

import argparse
import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from typing import List, Optional

from llm.evaluation.evaluator import ModelEvaluator


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI Automated GPT Model Evaluation Harness")
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        required=True,
        help="Path to trained PyTorch model checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/v2/tokenizer" if os.path.exists("models/v2/tokenizer") else "models/v1/tokenizer",
        help="Path to trained tokenizer directory (default: models/v2/tokenizer)",
    )
    parser.add_argument(
        "--prompts",
        "-p",
        type=str,
        default="evaluation-config/v2_benchmarks.json" if os.path.exists("evaluation-config/v2_benchmarks.json") else "evaluation-config/prompts.json",
        help="Path to evaluation prompts JSON file (default: evaluation-config/v2_benchmarks.json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="evaluations/v2",
        help="Base output evaluations directory (default: evaluations/v2)",
    )
    parser.add_argument(
        "--max-new-tokens",
        "-n",
        type=int,
        default=100,
        help="Maximum tokens to generate per prompt (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0.0 = greedy, default: 0.7)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-K sampling limit (default: 50)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-P nucleus sampling (default: 0.9)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.2,
        help="Repetition penalty factor (default: 1.2)",
    )
    parser.add_argument(
        "--top-candidates",
        type=int,
        default=10,
        help="Number of top candidate tokens to record per position (default: 10)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to first N prompts",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter evaluation to a specific prompt category",
    )
    parser.add_argument(
        "--prompt-id",
        type=str,
        default=None,
        help="Filter evaluation to one specific prompt ID",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing step evaluation directory if it exists",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling",
    )

    args = parser.parse_args(args_list)

    # Fallback to models/tokenizer if default path does not exist
    tokenizer_path = args.tokenizer
    if not os.path.exists(tokenizer_path) and os.path.exists("models/tokenizer"):
        tokenizer_path = "models/tokenizer"

    try:
        evaluator = ModelEvaluator(
            checkpoint_path=args.checkpoint,
            tokenizer_path=tokenizer_path,
            output_dir=args.output,
        )

        step_output_dir = evaluator.run_evaluation(
            prompts_file=args.prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            top_candidates_count=args.top_candidates,
            limit=args.limit,
            category=args.category,
            prompt_id=args.prompt_id,
            overwrite=args.overwrite,
            seed=args.seed,
            verbose=True,
        )
        return 0
    except FileExistsError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"\n[Error] Evaluation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
