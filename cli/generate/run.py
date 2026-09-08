#!/usr/bin/env python3
"""
CLI GPT Text Generation & Interactive Prompt REPL.

Usage:
    # 1. Automatic config load from config/yaml/generation.yaml:
    python -m cli.generate.run

    # 2. Single prompt execution:
    python -m cli.generate.run --prompt "def fibonacci(n):" --max-new-tokens 100

    # 3. Custom checkpoint:
    python -m cli.generate.run --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.config.defaults import get_preset
from llm.evaluation.generation_diagnostics import generate_tokens_with_diagnostics
from llm.gpt.model import GPTModel, ModelConfig
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.trajectory import BudgetConfig, BudgetController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI GPT Text Generation & Interactive Completion REPL"
    )
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/generation.yaml",
        help="Path to generation YAML config file (default: config/yaml/generation.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default=None,
        help="Path to trained PyTorch model checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/v2/tokenizer",
        help="Path to trained tokenizer directory (default: models/v2/tokenizer)",
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Architecture preset ('small', 'medium', etc.)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt string to complete (if omitted, starts interactive REPL)",
    )
    parser.add_argument(
        "--max-new-tokens",
        "-n",
        type=int,
        default=150,
        help="Maximum tokens to generate (default: 150)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0.0 = deterministic/greedy, 0.7 = creative)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-K candidate vocabulary filter (default: 50)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-P nucleus sampling threshold (default: 0.9)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Repetition penalty multiplier (default: 1.1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Execution target device",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Maximum deliberation tokens allowed inside <think>...</think> (e.g. 512, 1024)",
    )
    parser.add_argument(
        "--include-reasoning-metrics",
        action="store_true",
        default=False,
        help="Display token consumption and budget metrics for deliberation reasoning",
    )
    parser.add_argument(
        "--show-thoughts",
        action="store_true",
        default=False,
        help="Show raw internal <think> deliberation in output (default: False, cleans thoughts)",
    )
    return parser


def parse_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args, unknown = parser.parse_known_args(args_list)

    config_file = args.config or "config/yaml/generation.yaml"
    yaml_config = {}
    if os.path.exists(config_file):
        try:
            import yaml
            with open(config_file, "r", encoding="utf-8") as f:
                yaml_config = yaml.safe_load(f) or {}
            print(f"📄 Loaded generation configuration from '{config_file}'")
        except Exception as e:
            print(f"⚠️  Could not parse YAML config '{config_file}': {e}")

    parser.set_defaults(**yaml_config)
    return parser.parse_args(args_list)


def load_model(checkpoint_path: str, device: torch.device) -> Tuple[GPTModel, Dict[str, Any]]:
    """Load model checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' does not exist.")

    print(f"📦 Loading Checkpoint: '{checkpoint_path}'...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
        model_config = ModelConfig.from_dict(ckpt["model_config"])
    else:
        model_config = get_preset("medium")

    model_config.device = str(device)
    model = GPTModel(model_config)

    state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model = model.to(device=device)
    model.eval()

    return model, ckpt


def main(args_list: Optional[List[str]] = None) -> int:
    args = parse_args(args_list)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)

    if not args.checkpoint:
        print("❌ Error: No --checkpoint provided via CLI or config/yaml/generation.yaml")
        return 1

    try:
        model, ckpt_data = load_model(args.checkpoint, device)
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return 1

    candidate_tok_paths = [args.tokenizer, "models/v2/tokenizer", "models/tokenizer"]
    resolved_tok = None
    for tp in candidate_tok_paths:
        if tp and os.path.exists(tp):
            resolved_tok = tp
            break

    if resolved_tok:
        tokenizer = Tokenizer.load(resolved_tok)
    else:
        raise FileNotFoundError(f"Tokenizer not found at candidate paths: {candidate_tok_paths}")

    print("================================================================")
    print("           ✨ AUTOREGRESSIVE TEXT GENERATION REPL               ")
    print("================================================================")
    print(f"Device & Seed : {device} (seed={args.seed})")
    print(f"Temperature   : {args.temperature} | Top-K: {args.top_k} | Top-P: {args.top_p}")
    print(f"Rep Penalty   : {args.repetition_penalty}")
    print("================================================================\n")

    def display_completion(raw_text: str):
        if args.thinking_budget or "<think>" in raw_text:
            controller = BudgetController(BudgetConfig(
                thinking_budget=args.thinking_budget or 1024,
                strip_thoughts_for_user=not args.show_thoughts,
            ))
            reasoning_res = controller.process_completion(raw_text, tokenizer=tokenizer)
            print("\nAI:")
            print(reasoning_res.clean_solution, flush=True)
            if args.include_reasoning_metrics or args.thinking_budget:
                print(f"🧠 [Reasoning Tokens: {reasoning_res.reasoning_tokens_used} | Total Tokens: {reasoning_res.total_tokens_used}]")
                if reasoning_res.budget_exceeded:
                    print("⚠️  [Budget Exceeded: Deliberation forced to close]")
        else:
            print("\nAI:")
            print(raw_text, flush=True)
        print()

    if args.prompt:
        print(f"Prompt> {args.prompt}")
        res = generate_tokens_with_diagnostics(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=str(device),
        )
        display_completion(res["generated_text_only"])
        return 0

    print("Type a prompt and press Enter to generate text (type 'exit' to quit):\n")
    while True:
        try:
            prompt_input = input("Prompt> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting generation REPL.")
            break

        if not prompt_input:
            continue
        if prompt_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        res = generate_tokens_with_diagnostics(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_input,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=str(device),
        )
        display_completion(res["generated_text_only"])


    return 0


if __name__ == "__main__":
    sys.exit(main())
