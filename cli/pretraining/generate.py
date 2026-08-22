#!/usr/bin/env python3
"""
CLI GPT Interactive Text Generation Entrypoint with Automatic YAML Configuration Loading & Strict Validation.

Usage:
    # 1. Zero CLI arguments (loads config/yaml/generation.yaml automatically):
    PYTHONPATH=. python3 cli/generate.py

    # 2. Interactive REPL mode with specific checkpoint:
    PYTHONPATH=. python3 cli/generate.py --checkpoint checkpoints/v1_calibrated/checkpoint_medium_step_22000.pt

    # 3. Direct prompt mode:
    PYTHONPATH=. python3 cli/generate.py --prompt "The purpose of an operating system is" --max-new-tokens 100
"""

import argparse
import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from typing import List, Optional

import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    validate_required_config,
)
from llm.evaluation.generation_diagnostics import generate_tokens_with_diagnostics
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer


def generate_tokens(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
    stream: bool = True,
) -> str:
    res = generate_tokens_with_diagnostics(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        device=device,
    )
    if stream:
        print("\nAI: ", end="", flush=True)
        print(res["generated_text_only"], flush=True)
        print()
    return res["full_text"]


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Interactive Text Generation")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/generation.yaml", help="Path to generation YAML config file")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="Path to trained PyTorch model checkpoint (.pt)")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Path to trained tokenizer directory")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Preset architecture ('tiny', 'small', 'medium', etc.)")
    parser.add_argument("--context-length", "-l", type=int, default=None, help="Context length")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt text for generation (if omitted, enters interactive mode)")
    parser.add_argument("--max-new-tokens", "-n", type=int, default=None, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K sampling limit")
    parser.add_argument("--top-p", type=float, default=None, help="Top-P nucleus sampling threshold")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty multiplier")
    parser.add_argument("--stream", action="store_true", default=None, help="Enable streaming token output")

    args = parser.parse_args(args_list)

    yaml_cfg = load_yaml_config(args.config)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    # Validate required generation parameters
    required = ["checkpoint", "tokenizer", "preset"]
    try:
        validate_required_config(resolved, required_keys=required, config_path=args.config)
    except ConfigurationError as err:
        print(err)
        return 1

    checkpoint_path = resolved["checkpoint"]
    tokenizer_path = resolved["tokenizer"]
    preset_name = resolved["preset"]
    context_length = int(resolved.get("context_length", 1024))
    max_new_tokens = int(resolved.get("max_new_tokens", 150))
    temperature = float(resolved.get("temperature", 0.7))
    top_k = int(resolved.get("top_k", 50))
    top_p = float(resolved.get("top_p", 0.9))
    repetition_penalty = float(resolved.get("repetition_penalty", 1.1))
    stream = bool(resolved.get("stream", True))
    prompt = resolved.get("prompt")

    # Authoritative tokenizer path check - fail clearly without silent fallbacks
    if not os.path.exists(tokenizer_path):
        print(f"[Generator Error] Tokenizer directory not found: '{tokenizer_path}'")
        return 1

    print(f"[Generator] Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Generator] Device selected: '{device}'")

    if not os.path.exists(checkpoint_path):
        print(f"[Generator Error] Checkpoint file not found at '{checkpoint_path}'.")
        return 1

    print(f"[Generator] Loading model checkpoint weights from '{checkpoint_path}'...")
    model_config = get_preset(preset_name, vocab_size=len(tokenizer.vocab), context_length=context_length)
    model = GPTModel(model_config).to(device)

    ckpt_data = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
    model.load_state_dict(state_dict)
    model.eval()

    print(f"[Generator] Model loaded successfully! Preset: '{preset_name}' (Step: {ckpt_data.get('step', 'N/A') if isinstance(ckpt_data, dict) else 'N/A'})")

    if prompt:
        print(f"\nPrompt> {prompt}")
        generate_tokens(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            device=device,
            stream=stream,
        )
        return 0

    # REPL mode
    print("\n" + "=" * 65)
    print("         Interactive GPT Generation REPL (Type 'exit' to quit)    ")
    print("=" * 65)
    print(f"Model: {preset_name} | Context: {context_length} | Temp: {temperature} | Top-K: {top_k} | Top-P: {top_p} | Stream: {stream}")
    print("Type a prompt and press Enter to generate text:\n")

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

        generate_tokens(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_input,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            device=device,
            stream=stream,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
