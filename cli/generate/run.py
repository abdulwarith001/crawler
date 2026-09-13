#!/usr/bin/env python3
"""
CLI GPT Text Generation & Interactive Prompt REPL.

Provides raw next-token autoregressive completion without any conversational framing
or hidden template injections.

Usage:
    # 1. Automatic config load from config/yaml/generation.yaml:
    python3 -m cli.generate.run

    # 2. Single prompt execution:
    python3 -m cli.generate.run --prompt "def fibonacci(n):" --max-new-tokens 100

    # 3. Custom checkpoint:
    python3 -m cli.generate.run --checkpoint checkpoints/best_checkpoint.pt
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
from llm.generate.sampler import SamplerConfig, generate_completion, generate_stream
from llm.gpt.model import GPTModel, ModelConfig
from llm.tokenizer.tokenizer import Tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI GPT Raw Text Generation & Autoregressive Completion REPL"
    )
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/generate/generation.yaml",
        help="Path to generation YAML config file (default: config/yaml/generate/generation.yaml)",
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
        default="models/tokenizer",
        help="Path to trained tokenizer directory (default: models/tokenizer)",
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
        default=0.2,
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
        "--stream",
        action="store_true",
        default=True,
        help="Stream tokens live to terminal stdout (default: True)",
    )
    parser.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="Disable streaming and print completion upon finish",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        default=False,
        help="Display per-token top candidates and diagnostic metrics",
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
    return parser


def parse_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args, _ = parser.parse_known_args(args_list)

    config_file = args.config or "config/yaml/generate/generation.yaml"
    if not os.path.exists(config_file) and os.path.exists("config/yaml/generation.yaml"):
        config_file = "config/yaml/generation.yaml"
    yaml_config = {}
    if os.path.exists(config_file):
        try:
            import yaml
            with open(config_file, "r", encoding="utf-8") as f:
                yaml_config = yaml.safe_load(f) or {}
            print(f"Loaded generation configuration from '{config_file}'")
        except Exception as e:
            print(f"Could not parse YAML config '{config_file}': {e}")

    parser.set_defaults(**yaml_config)
    return parser.parse_args(args_list)


def load_model(checkpoint_path: str, device: torch.device) -> Tuple[GPTModel, Dict[str, Any]]:
    """Load model checkpoint extracting architecture parameters directly from weights."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' does not exist.")

    print(f"Loading Checkpoint: '{checkpoint_path}'...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
        model_config = ModelConfig.from_dict(ckpt["model_config"])
    elif "model_config" in ckpt and isinstance(ckpt.get("model_config"), ModelConfig):
        model_config = ckpt["model_config"]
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


def run_prompt_completion(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt: str,
    sampler_cfg: SamplerConfig,
    stream: bool = True,
    diagnostics: bool = False,
) -> None:
    """Execute raw prompt completion with streaming or diagnostics."""
    if diagnostics:
        res = generate_tokens_with_diagnostics(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=sampler_cfg.max_new_tokens,
            temperature=sampler_cfg.temperature,
            top_k=sampler_cfg.top_k,
            top_p=sampler_cfg.top_p,
            repetition_penalty=sampler_cfg.repetition_penalty,
            device=sampler_cfg.device,
        )
        print("\nCompletion:")
        print(res["generated_text_only"], flush=True)
        print()
        return

    prompt_ids = tokenizer.encode(prompt, allowed_special=True)
    if not prompt_ids:
        prompt_ids = [3]

    print("\nCompletion: ", end="", flush=True)
    if stream:
        generator = generate_stream(model, tokenizer, prompt_ids, config=sampler_cfg)
        result = None
        try:
            while True:
                chunk = next(generator)
                print(chunk, end="", flush=True)
        except StopIteration as e:
            result = e.value
        print()
        if result:
            print(f"\n[{result.finish_reason} | {len(result.token_ids)} tokens in {result.generation_time:.2f}s ({result.tokens_per_second:.1f} tok/s)]\n")
    else:
        result = generate_completion(model, tokenizer, prompt_ids, config=sampler_cfg)
        print(result.text, flush=True)
        print(f"\n[{result.finish_reason} | {len(result.token_ids)} tokens in {result.generation_time:.2f}s ({result.tokens_per_second:.1f} tok/s)]\n")


def main(args_list: Optional[List[str]] = None) -> int:
    args = parse_args(args_list)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)

    checkpoint_path = args.checkpoint or "checkpoints/best_checkpoint.pt"
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at '{checkpoint_path}'.")
        print("Please provide a valid --checkpoint path or update config/yaml/generation.yaml.")
        return 1

    try:
        model, _ = load_model(checkpoint_path, device)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return 1

    candidate_tok_paths = [args.tokenizer, "models/tokenizer", "models/v3/tokenizer"]
    resolved_tok = None
    for tp in candidate_tok_paths:
        if tp and os.path.exists(tp):
            resolved_tok = tp
            break

    if resolved_tok:
        tokenizer = Tokenizer.load(resolved_tok)
    else:
        raise FileNotFoundError(f"Tokenizer not found at candidate paths: {candidate_tok_paths}")

    sampler_cfg = SamplerConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        device=str(device),
    )

    print("=" * 65)
    print("        ✨ NYLON RAW AUTOREGRESSIVE GENERATION REPL              ")
    print("=" * 65)
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Tokenizer   : {resolved_tok}")
    print(f"Device      : {device} (seed={args.seed})")
    print(f"Sampling    : temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, rep_pen={args.repetition_penalty}")
    print("=" * 65 + "\n")

    if args.prompt:
        print(f"Prompt> {args.prompt}")
        run_prompt_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            sampler_cfg=sampler_cfg,
            stream=args.stream,
            diagnostics=args.diagnostics,
        )
        return 0

    print("Type raw text and press Enter to generate continuation (type 'exit' to quit):\n")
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

        run_prompt_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_input,
            sampler_cfg=sampler_cfg,
            stream=args.stream,
            diagnostics=args.diagnostics,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
