#!/usr/bin/env python3
"""
CLI GPT Interactive Text Generation Entrypoint.

Allows prompting a trained GPT checkpoint interactively or via CLI flag with streaming token generation.

Usage:
    # 1. Interactive REPL mode:
    PYTHONPATH=. .venv/bin/python generate.py --checkpoint checkpoints/best_checkpoint_medium.pt

    # 2. Direct prompt mode:
    PYTHONPATH=. .venv/bin/python generate.py --prompt "Repository: abdulwarith001/always-secure\nPath: src/app/page.tsx\nCode:" --max-new-tokens 100
"""

import argparse
import os
import sys
from typing import List, Optional

import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer


def generate_tokens(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
    stream: bool = True,
) -> str:
    """
    Generate auto-regressive continuation text for a given prompt string.
    """
    model.eval()

    # 1. Encode prompt
    prompt_ids = tokenizer.encode(prompt, allowed_special=True)
    if not prompt_ids:
        prompt_ids = [tokenizer.vocab.eos_token_id or 3]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    context_length = model.model_config.context_length

    if stream:
        print("\nAI: ", end="", flush=True)

    generated_ids = prompt_ids.copy()
    eos_id = tokenizer.vocab._special_token_to_id.get("<|endoftext|>", tokenizer.vocab._special_token_to_id.get("<eos>", 3))

    last_text = prompt

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop to context window if input exceeds max context length
            idx_cond = input_ids[:, -context_length:]
            
            # Forward pass
            logits = model(idx_cond)
            logits = logits[:, -1, :]  # Shape: [1, vocab_size]

            # Apply repetition penalty
            if repetition_penalty > 1.0:
                for token_id in set(generated_ids):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            # Apply temperature
            if temperature > 0.0:
                logits = logits / temperature

                # Top-K filtering
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # Top-P (Nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            token_id = next_token.item()
            if token_id == eos_id:
                break

            generated_ids.append(token_id)
            input_ids = torch.cat((input_ids, next_token), dim=1)

            if stream:
                current_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
                delta_text = current_text[len(last_text):]
                print(delta_text, end="", flush=True)
                last_text = current_text

    if stream:
        print("\n")

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Interactive Text Generation")
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default="checkpoints/best_checkpoint_medium.pt",
        help="Path to trained PyTorch model checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/tokenizer",
        help="Path to trained tokenizer directory",
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Preset architecture ('tiny', 'small', 'medium', 'base', etc.)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt text for generation (if omitted, enters interactive mode)",
    )
    parser.add_argument(
        "--max-new-tokens",
        "-n",
        type=int,
        default=100,
        help="Maximum tokens to generate (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0.0 = greedy, >1.0 = creative, default: 0.7)",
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
        help="Repetition penalty factor (>1.0 reduces repeated tokens/spaces, default: 1.2)",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Context length used during training (default: auto-detected)",
    )

    args = parser.parse_args(args_list)

    # 1. Device Selection
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Generator] Device selected: '{device}'")

    # 2. Load Tokenizer
    if not os.path.exists(args.tokenizer):
        print(f"[Error] Tokenizer directory '{args.tokenizer}' not found.", file=sys.stderr)
        return 1
    tokenizer = Tokenizer.load(args.tokenizer)
    print(f"[Generator] Loaded tokenizer from '{args.tokenizer}' (Vocab: {len(tokenizer.vocab):,} tokens)")

    # 3. Load Model Checkpoint Weights
    if not os.path.exists(args.checkpoint):
        print(f"[Error] Checkpoint file '{args.checkpoint}' not found.", file=sys.stderr)
        return 1

    print(f"[Generator] Loading model checkpoint weights from '{args.checkpoint}'...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    # Auto-detect architecture preset if not explicitly specified
    preset = args.preset
    context_len = args.context_length

    if not preset:
        ckpt_name = os.path.basename(args.checkpoint).lower()
        if "medium" in ckpt_name or "base" in ckpt_name:
            preset = "medium"
        elif "small" in ckpt_name:
            preset = "small"
        elif "large" in ckpt_name:
            preset = "large"
        else:
            preset = "tiny"

    if not context_len:
        if preset in ("medium", "base"):
            context_len = 1024
        elif preset == "large":
            context_len = 1024
        else:
            context_len = 512

    model_config = get_preset(preset, vocab_size=len(tokenizer.vocab), context_length=context_len)
    model = GPTModel(model_config).to(device)

    model.load_state_dict(state_dict)
    step = checkpoint.get("step", "unknown") if isinstance(checkpoint, dict) else "unknown"
    loss = checkpoint.get("best_loss", "unknown") if isinstance(checkpoint, dict) else "unknown"
    print(f"[Generator] Model loaded successfully! Preset: '{preset}' (Context: {context_len}, Step: {step}, Best Loss: {loss})")

    # 4. Prompt Mode vs Interactive REPL Mode
    if args.prompt:
        print("\n" + "=" * 60)
        print(f"PROMPT: {repr(args.prompt)}")
        print("=" * 60)
        generate_tokens(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device,
            stream=True,
        )
        return 0

    # Interactive REPL Mode
    print("\n=================================================================")
    print("         Interactive GPT Generation REPL (Type 'exit' to quit)    ")
    print("=================================================================")
    print(f"Model: {preset} | Temp: {args.temperature} | Top-K: {args.top_k} | Top-P: {args.top_p} | Rep Penalty: {args.repetition_penalty}")
    print("Type a prompt and press Enter to generate text:\n")

    while True:
        try:
            prompt_input = input("Prompt> ")
            if not prompt_input.strip():
                continue
            if prompt_input.strip().lower() in ("exit", "quit", "q"):
                print("Exiting Generator REPL. Goodbye!")
                break
            
            print("-" * 60)
            generate_tokens(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_input,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                device=device,
                stream=True,
            )
            print("-" * 60 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Generator REPL. Goodbye!")
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
