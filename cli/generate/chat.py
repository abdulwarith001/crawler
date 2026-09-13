#!/usr/bin/env python3
"""
Interactive CLI Chat REPL for Nylon Post-Trained Models.

Supports all post-training checkpoints:
- Stage 3: Supervised Fine-Tuning (SFT)
- Stage 4: Verifiable Reasoning Reinforcement Learning (VRRL / GRPO)
- Stage 5: Direct Preference Optimization (DPO)

Features:
- Live token-by-token streaming with multi-string stop guards (\\nUser:, \\nSystem:).
- Internal reasoning trace visualization (<thought>...</thought> blocks) with toggle.
- Turn-based history pruning preserving system persona within context limits.
- Automatic architecture configuration loading directly from checkpoint metadata.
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
from llm.config.yaml_config import load_yaml_config, merge_cli_args
from llm.generate.sampler import SamplerConfig, generate_stream, resolve_eos_id
from llm.gpt.model import GPTModel, ModelConfig
from llm.sft.formatting import SFTFormatter
from llm.tokenizer.tokenizer import Tokenizer

# ANSI styling codes for terminal aesthetics
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def prune_history_to_context(
    history: List[Dict[str, str]],
    tokenizer: Tokenizer,
    max_allowed_tokens: int,
) -> List[Dict[str, str]]:
    """
    Prunes dialogue history from oldest turns while strictly preserving the system turn
    and the latest user turn.
    """
    if len(history) <= 2:
        return history

    system_turn = [history[0]] if history[0].get("role") == "system" else []
    dialogue_turns = history[1:] if system_turn else history[:]

    if not dialogue_turns:
        return history

    # Always preserve the latest turn
    latest_turn = [dialogue_turns[-1]]
    past_turns = dialogue_turns[:-1]

    while past_turns:
        candidate_history = system_turn + past_turns + latest_turn
        prompt_text = SFTFormatter.format_inference_prompt(candidate_history)
        token_count = len(tokenizer.encode(prompt_text, allowed_special=True))
        if token_count <= max_allowed_tokens:
            return candidate_history
        # Prune oldest past turns
        if len(past_turns) >= 2:
            past_turns = past_turns[2:]
        else:
            past_turns = past_turns[1:]

    return system_turn + latest_turn


class ThoughtStreamFilter:
    """
    Filters and formats reasoning traces (<thought>...</thought>) live in the terminal.
    """

    def __init__(self, show_thoughts: bool = True) -> None:
        self.show_thoughts = show_thoughts
        self.in_thought = False
        self.thought_buffer = ""
        self.full_reply_buffer = ""

    def process_chunk(self, chunk: str) -> None:
        self.full_reply_buffer += chunk

        if not self.show_thoughts:
            # If hiding thoughts, only stream text outside <thought>...</thought>
            if "<thought>" in self.full_reply_buffer and not self.in_thought:
                self.in_thought = True
            if "</thought>" in self.full_reply_buffer and self.in_thought:
                self.in_thought = False
                after_thought = self.full_reply_buffer.split("</thought>", 1)[-1]
                print(after_thought.lstrip("\n"), end="", flush=True)
                self.full_reply_buffer = ""
            elif not self.in_thought and "<thought>" not in self.full_reply_buffer:
                print(chunk, end="", flush=True)
            return

        # Showing thoughts with visual styling
        if "<thought>" in chunk and not self.in_thought:
            self.in_thought = True
            parts = chunk.split("<thought>", 1)
            if parts[0]:
                print(parts[0], end="", flush=True)
            print(f"\n{DIM}{CYAN}🧠 [Thinking]{RESET}\n{DIM}", end="", flush=True)
            if parts[1]:
                print(parts[1], end="", flush=True)
            return

        if "</thought>" in chunk and self.in_thought:
            self.in_thought = False
            parts = chunk.split("</thought>", 1)
            if parts[0]:
                print(parts[0], end="", flush=True)
            print(f"{RESET}\n{BOLD}{GREEN}Assistant:{RESET} ", end="", flush=True)
            if parts[1]:
                print(parts[1].lstrip("\n"), end="", flush=True)
            return

        print(chunk, end="", flush=True)


def generate_streaming_chat_reply(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt_text: str,
    sampler_cfg: SamplerConfig,
    show_thoughts: bool = True,
) -> str:
    """
    Streams assistant reply to terminal with reasoning visualization and stop guard enforcement.
    """
    prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)
    filter_handler = ThoughtStreamFilter(show_thoughts=show_thoughts)

    # Initial Assistant prompt header if not in thought mode
    print(f"{BOLD}{GREEN}Assistant:{RESET} ", end="", flush=True)

    stream = generate_stream(model, tokenizer, prompt_ids, config=sampler_cfg)
    full_text = ""
    try:
        while True:
            chunk = next(stream)
            filter_handler.process_chunk(chunk)
            full_text += chunk
    except StopIteration as e:
        res = e.value
        full_text = res.text

    print(RESET)
    return full_text.strip()


def run_chat_repl(
    checkpoint_path: str,
    tokenizer_path: str,
    preset_name: str = "medium",
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    show_thoughts: bool = True,
    device_name: str = "auto",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and device_name in ("auto", "cuda") else (
        "mps" if torch.backends.mps.is_available() and device_name in ("auto", "mps") else "cpu"
    ))

    print(f"Loading Tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    print(f"Loading Model Checkpoint from '{checkpoint_path}'...")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt_data, dict) and "model_config" in ckpt_data and isinstance(ckpt_data["model_config"], dict):
        model_config = ModelConfig.from_dict(ckpt_data["model_config"])
    elif isinstance(ckpt_data, dict) and isinstance(ckpt_data.get("model_config"), ModelConfig):
        model_config = ckpt_data["model_config"]
    else:
        model_config = get_preset(preset_name, vocab_size=len(tokenizer.vocab), context_length=2048)

    model_config.device = str(device)
    model = GPTModel(model_config).to(device)

    state_dict = ckpt_data.get("model_state_dict", ckpt_data.get("model", ckpt_data))
    clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model.eval()

    default_sys = system_prompt or (
        "You are Nylon (Nylon V1), an AI assistant created by Abdulwarith to empower engineers, "
        "researchers, and builders with complex problem solving, software engineering, and mathematical reasoning."
    )

    ctx_len = getattr(model_config, "context_length", 2048)
    safe_prompt_budget = max(ctx_len - max_new_tokens - 64, 256)

    sampler_cfg = SamplerConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        stop_strings=["\nUser:", "\nSystem:", "\nuser:", "\nsystem:"],
        device=str(device),
    )

    print("\n" + "=" * 70)
    print("         🧶 Nylon V1 Interactive Chat REPL (Type 'exit' to quit)     ")
    print("=" * 70)
    print(f"Checkpoint    : {checkpoint_path}")
    print(f"Context Limit : {ctx_len} tokens")
    print(f"Thoughts View : {'Visible (🧠)' if show_thoughts else 'Hidden'}")
    print(f"System Persona: {default_sys}")
    print("Commands      : 'clear' to reset dialogue, 'exit' or 'quit' to exit\n")

    history: List[Dict[str, str]] = [{"role": "system", "content": default_sys}]

    while True:
        try:
            user_input = input(f"{BOLD}User>{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            history = [{"role": "system", "content": default_sys}]
            print(f"{YELLOW}[History Cleared]{RESET}\n")
            continue

        history.append({"role": "user", "content": user_input})

        # History-aware context sliding
        history = prune_history_to_context(history, tokenizer, max_allowed_tokens=safe_prompt_budget)
        prompt_text = SFTFormatter.format_inference_prompt(history)

        reply = generate_streaming_chat_reply(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            sampler_cfg=sampler_cfg,
            show_thoughts=show_thoughts,
        )

        history.append({"role": "assistant", "content": reply})
        print()


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI Nylon Interactive Chat REPL")
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/generate/chat.yaml",
        help="Path to chat YAML config file (default: config/yaml/generate/chat.yaml)",
    )
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="Model Checkpoint path (.pt)")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Model preset architecture")
    parser.add_argument("--system-prompt", "-s", type=str, default=None, help="System persona prompt string")
    parser.add_argument("--max-new-tokens", "-n", type=int, default=None, help="Max tokens per assistant turn")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K candidate filter")
    parser.add_argument("--top-p", type=float, default=None, help="Top-P nucleus filter")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty scale")
    parser.add_argument(
        "--show-thoughts",
        action="store_true",
        default=None,
        help="Explicitly show reasoning traces (<thought> blocks)",
    )
    parser.add_argument(
        "--hide-thoughts",
        dest="show_thoughts",
        action="store_false",
        help="Hide internal reasoning traces and only output final answers",
    )
    parser.add_argument("--device", type=str, default=None, help="Target device ('auto', 'cuda', 'mps', 'cpu')")

    args = parser.parse_args(args_list)

    # Load YAML config defaults and merge CLI overrides
    cfg_path = args.config
    if not os.path.exists(cfg_path) and os.path.exists("config/yaml/chat.yaml"):
        cfg_path = "config/yaml/chat.yaml"
    yaml_cfg = load_yaml_config(cfg_path) if os.path.exists(cfg_path) else {}
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    checkpoint_path = (
        resolved.get("checkpoint")
        or "checkpoints/dpo/best_checkpoint_medium_dpo.pt"
    )
    tokenizer_path = resolved.get("tokenizer") or "models/tokenizer"
    preset_name = resolved.get("preset") or "medium"
    system_prompt = resolved.get("system_prompt")
    max_new_tokens = int(resolved.get("max_new_tokens") or 512)
    temperature = float(resolved.get("temperature") if resolved.get("temperature") is not None else 0.7)
    top_k = int(resolved.get("top_k") or 50)
    top_p = float(resolved.get("top_p") if resolved.get("top_p") is not None else 0.9)
    repetition_penalty = float(resolved.get("repetition_penalty") if resolved.get("repetition_penalty") is not None else 1.1)
    show_thoughts = resolved.get("show_thoughts") if resolved.get("show_thoughts") is not None else True
    device_name = resolved.get("device") or "auto"

    if not os.path.exists(tokenizer_path):
        for alt_path in ["models/tokenizer", "models/v3/tokenizer", "models/v2/tokenizer"]:
            if os.path.exists(alt_path):
                tokenizer_path = alt_path
                break

    try:
        run_chat_repl(
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            preset_name=preset_name,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            show_thoughts=show_thoughts,
            device_name=device_name,
        )
    except FileNotFoundError as e:
        print(f"\n{YELLOW}Setup Notice:{RESET} {e}")
        print("Tip: Provide an existing checkpoint via: python3 -m cli.generate.chat --checkpoint <path_to_checkpoint.pt>")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
