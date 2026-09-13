"""
Interactive CLI Chat REPL for SFT Models with Streaming Generation and Automatic YAML Config Loading.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.config.defaults import get_preset
from llm.config.yaml_config import load_yaml_config, merge_cli_args
from llm.gpt.model import GPTModel, ModelConfig
from llm.sft.formatting import SFTFormatter
from llm.tokenizer.tokenizer import Tokenizer


def generate_streaming_reply(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt_text: str,
    max_new_tokens: int = 250,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
) -> str:
    prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids = prompt_ids.copy()
    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)

    print("Assistant: ", end="", flush=True)
    generated_tokens_list = []

    model_config = getattr(model, "model_config", getattr(model, "config", None))
    ctx_len = getattr(model_config, "context_length", 1024)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            cond_input = input_tensor if input_tensor.size(1) <= ctx_len else input_tensor[:, -ctx_len:]
            logits = model(cond_input)[:, -1, :]

            if repetition_penalty != 1.0:
                for token_id in set(generated_ids):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1).item()
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).item()

            if next_id == eos_id:
                break

            generated_ids.append(next_id)
            generated_tokens_list.append(next_id)

            piece = tokenizer.decode([next_id], skip_special_tokens=False)
            if len(generated_tokens_list) == 1 and piece.startswith(" "):
                piece = piece.lstrip(" ")
            print(piece, end="", flush=True)

            input_tensor = torch.cat((input_tensor, torch.tensor([[next_id]], device=device)), dim=1)

    print()
    return tokenizer.decode(generated_tokens_list, skip_special_tokens=True).strip()


def run_chat_repl(
    checkpoint_path: str,
    tokenizer_path: str,
    preset_name: str = "medium",
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 250,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
) -> None:
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"[Chat] Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    print(f"[Chat] Loading model checkpoint from '{checkpoint_path}'...")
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

    default_sys = system_prompt or "You are Nylon V1, a helpful AI engineering and reasoning assistant created by Abdulwarith to support and carry developers through complex technical challenges."

    print("\n" + "=" * 70)
    print("         🧶 Nylon V1 Interactive Chat REPL (Type 'exit' to quit)     ")
    print("=" * 70)
    print(f"System Persona: {default_sys}")

    history: List[dict] = [{"role": "system", "content": default_sys}]

    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            history = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("[History Cleared]")
            continue

        history.append({"role": "user", "content": user_input})
        prompt_text = SFTFormatter.format_inference_prompt(history)

        reply = generate_streaming_reply(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            device=device,
        )

        history.append({"role": "assistant", "content": reply})


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI Stage 2 SFT Interactive Chat REPL")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft/sft.yaml", help="Path to SFT YAML config file")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="SFT Model Checkpoint path")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Model preset architecture")
    parser.add_argument("--system-prompt", "-s", type=str, default=None, help="Optional system prompt string")
    parser.add_argument("--max-new-tokens", "-n", type=int, default=None, help="Max tokens to generate per turn")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")

    args = parser.parse_args(args_list)

    # Load YAML config defaults and merge CLI overrides
    cfg_path = args.config
    if not os.path.exists(cfg_path) and os.path.exists("config/yaml/sft.yaml"):
        cfg_path = "config/yaml/sft.yaml"
    yaml_cfg = load_yaml_config(cfg_path)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    checkpoint_path = resolved.get("checkpoint") or "checkpoints/v1_sft/best_checkpoint_medium.pt"
    tokenizer_path = resolved.get("tokenizer") or "models/v1/tokenizer"
    preset_name = resolved.get("preset") or "medium"
    system_prompt = resolved.get("system_prompt")
    max_new_tokens = int(resolved.get("max_new_tokens") or 250)
    temperature = float(resolved.get("temperature") if resolved.get("temperature") is not None else 0.7)

    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    run_chat_repl(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        preset_name=preset_name,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
