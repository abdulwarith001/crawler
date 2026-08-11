"""
CLI Evaluation Tool for Stage 2 SFT Models with Automatic YAML Config Loading.
Evaluates instruction following, assistant role response behavior, formatting, and technical accuracy.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.config.yaml_config import load_yaml_config, merge_cli_args
from llm.gpt.model import GPTModel
from llm.sft.formatting import SFTFormatter
from llm.tokenizer.tokenizer import Tokenizer


BENCHMARK_PROMPTS = [
    {
        "id": "code_express_cors",
        "category": "coding",
        "user": "How do I fix a CORS error in Express?",
    },
    {
        "id": "code_python_list",
        "category": "coding",
        "user": "Why does Python modify my original list when I only wanted to modify a copy?",
    },
    {
        "id": "sys_os_kernel",
        "category": "systems",
        "user": "What is the purpose of an operating system kernel?",
    },
    {
        "id": "sys_tcp_udp",
        "category": "systems",
        "user": "Explain the difference between TCP and UDP.",
    },
    {
        "id": "code_ts_bst",
        "category": "coding",
        "user": "Write a TypeScript function to perform binary search on a sorted array.",
    },
    {
        "id": "code_react_rerender",
        "category": "coding",
        "user": "Why does this React component keep re-rendering infinitely?",
    },
    {
        "id": "sys_deadlock",
        "category": "systems",
        "user": "What is a deadlock in concurrent programming?",
    },
    {
        "id": "sys_virtual_memory",
        "category": "systems",
        "user": "How does virtual memory work in operating systems?",
    },
    {
        "id": "completion_france",
        "category": "general_knowledge",
        "user": "The capital of France is",
    },
]


def evaluate_sft_model(
    checkpoint_path: str,
    tokenizer_path: str,
    preset_name: str = "medium",
    max_new_tokens: int = 150,
    temperature: float = 0.7,
    device: str = "cpu",
) -> Dict[str, Any]:
    tokenizer = Tokenizer.load(tokenizer_path)
    model_config = get_preset(preset_name, vocab_size=len(tokenizer.vocab), context_length=1024)
    model = GPTModel(model_config).to(device)

    ckpt_data = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
    model.load_state_dict(state_dict)
    model.eval()

    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)
    results = []

    print("\n" + "=" * 70)
    print("STAGE 2 SFT BENCHMARK EVALUATION")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 70)

    for item in BENCHMARK_PROMPTS:
        pid = item["id"]
        category = item["category"]
        user_input = item["user"]

        messages = [{"role": "user", "content": user_input}]
        prompt_text = SFTFormatter.format_inference_prompt(messages)

        prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        generated_ids = prompt_ids.copy()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(input_tensor)[:, -1, :]
                if temperature > 0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1).item()
                else:
                    next_id = torch.argmax(logits, dim=-1).item()

                if next_id == eos_id:
                    break

                generated_ids.append(next_id)
                input_tensor = torch.cat((input_tensor, torch.tensor([[next_id]], device=device)), dim=1)

        raw_gen_text = tokenizer.decode(generated_ids[len(prompt_ids):], skip_special_tokens=True).strip()

        print(f"\n[{category.upper()}] Prompt: {user_input!r}")
        print(f"Response: {raw_gen_text!r}\n" + "-" * 70)

        results.append({
            "id": pid,
            "category": category,
            "user_prompt": user_input,
            "generated_response": raw_gen_text,
            "response_token_count": len(generated_ids) - len(prompt_ids),
        })

    return {"checkpoint": checkpoint_path, "results": results}


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI Stage 2 SFT Evaluation Tool")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/eval.yaml", help="Path to evaluation YAML config file")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="SFT Checkpoint path")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--preset", "-p", type=str, default=None, help="Model preset architecture")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output JSON evaluation report")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")

    args = parser.parse_args(args_list)

    # Load YAML config defaults and merge CLI overrides
    yaml_cfg = load_yaml_config(args.config)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    checkpoint_path = resolved.get("checkpoint") or "checkpoints/v1_sft/best_checkpoint_medium.pt"
    tokenizer_path = resolved.get("tokenizer") or "models/v1/tokenizer"
    preset_name = resolved.get("preset") or "medium"
    output_path = resolved.get("output") or "evaluations/sft_eval.json"
    temperature = float(resolved.get("temperature") if resolved.get("temperature") is not None else 0.7)

    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_data = evaluate_sft_model(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        preset_name=preset_name,
        temperature=temperature,
        device=device,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print(f"\nEvaluation complete. Report saved to '{output_path}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
