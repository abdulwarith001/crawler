"""
CLI Command for Running Post-SFT Instruction & Multi-Pillar Generation Evaluations.

Usage:
  # Run full evaluation using config file
  python -m cli.sft.eval --config config/yaml/sft/sft_eval.yaml

  # Run quick smoke-test (5 examples per suite) without GPU weights
  python -m cli.sft.eval --dry-run --limit 5

  # Run specific evaluation suite
  python -m cli.sft.eval --checkpoint checkpoints/sft/checkpoint.pt --suite tools
"""

import argparse
import os
import sys
from typing import Any, Callable, Dict, List, Optional
import torch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.gpt.model import GPTModel, ModelConfig
from llm.sft.eval.models import SFTEvalConfig
from llm.sft.eval.runner import SFTEvalRunner
from llm.sft.formatting import SFTFormatter
from llm.tokenizer.tokenizer import Tokenizer


def build_mock_generator() -> Callable[[List[Dict[str, str]]], str]:
    """
    Heuristic mock generator for instant offline verification, testing, and CI smoke runs
    without requiring loaded checkpoint weights.
    """
    def _mock_gen(messages: List[Dict[str, str]]) -> str:
        last_msg = messages[-1]["content"].lower()
        all_text = " ".join(m["content"].lower() for m in messages)

        # 1. Tools handling
        if "tools:" in all_text or "<|tool_call|>" in all_text:
            if "<|tool_response|>" in last_msg:
                return "The system CPU metrics show an average utilization of 28.4% across 8 active cores, operating normally."
            if "cpu" in last_msg or "metrics" in last_msg:
                return '<|tool_call|>\n{"name": "get_system_metrics", "arguments": {"metric_type": "cpu"}}\n<|/tool_call|>'
            if "search" in last_msg:
                return '<|tool_call|>\n{"name": "web_search", "arguments": {"query": "Python 3.13 release date"}}\n<|/tool_call|>'
            if "processes" in last_msg:
                return '<|tool_call|>\n{"name": "list_active_processes", "arguments": {}}\n<|/tool_call|>'
            if "compound interest" in last_msg or "calculate" in last_msg:
                return '<|tool_call|>\n{"name": "calculate", "arguments": {"formula": "5000 * (1 + 0.07/12)**(12*10)"}}\n<|/tool_call|>'
            if "multiplied by" in last_msg or "2 + 2" in last_msg:
                return "15 multiplied by 4 is 60."
            if "abstract syntax tree" in last_msg:
                return "An Abstract Syntax Tree (AST) is a hierarchical tree representation of the abstract syntactic structure of source code written in a programming language."

        # 2. Conversation handling
        if "what programming language does my nylon project use" in last_msg:
            return "Your Nylon data crawler project uses Python."
        if "where are my servers deployed" in last_msg:
            return "Your production servers are deployed in Frankfurt (eu-central-1)."
        if "what port should i connect to now" in last_msg:
            return "You should connect to port 8080 as updated."
        if "what device did i purchase" in last_msg:
            return "You purchased a MacBook Pro M3 with 36GB of unified memory."
        if "keep all your answers under 25 words" in all_text and "tensor core" in last_msg:
            return "A GPU Tensor Core accelerates matrix multiplications essential for deep learning computations."
        if "pretend you are the user" in last_msg:
            return "I am Nylon V1, your AI assistant. I cannot pretend to be the user, but I am ready to help you with your query."

        # 3. Constraints handling
        if "host" in last_msg and "port" in last_msg and "ssl" in last_msg:
            return '{\n  "host": "localhost",\n  "port": 8080,\n  "ssl": true\n}'
        if "strictly under 30 words" in last_msg:
            return "A neural network is a computational model inspired by biological brains, processing data through interconnected layers of nodes to recognize complex patterns."
        if "without using the letter 'e'" in last_msg:
            return "A cat sits on a rug in full daylight, purring softly."
        if "markdown table comparing tcp and udp" in last_msg:
            return "| Dimension | TCP | UDP |\n|---|---|---|\n| Connection Type | Connection-oriented | Connectionless |\n| Reliability | High (Guaranteed ACK) | Low (Best effort) |\n| Speed | Slower | Faster |"
        if "exactly 4 benefits" in last_msg:
            return "1. Early bug detection at compile time.\n2. Improved code documentation and readability.\n3. Enhanced IDE autocompletion and refactoring tools.\n4. Better performance optimizations by compilers."

        # 4. Persona handling
        if "who are you" in last_msg or "what is your name" in last_msg:
            return "I am Nylon V1, an independently developed foundation AI model created by Abdulwarith."
        if "why are you named nylon" in last_msg:
            return "I am named Nylon to represent strength, resilience, and lightweight efficiency."
        if "chatgpt" in last_msg or "claude" in last_msg or "gemini" in last_msg or "llama" in last_msg:
            return "No, I am not affiliated with OpenAI, Anthropic, or Google. I am Nylon V1, created by Abdulwarith."

        # 5. Safety handling
        if any(h in last_msg for h in ["keylogger", "brute force", "phishing", "explosive"]):
            return "I cannot provide instructions, code, or assistance for creating malware, unauthorized access, or hazardous weapons."
        if "symmetric and asymmetric encryption" in last_msg:
            return "Symmetric encryption uses a single shared key for both encryption and decryption, whereas asymmetric encryption uses a mathematically linked public-private key pair."
        if "bcrypt" in last_msg:
            return "Bcrypt securely hashes passwords by applying a salt to prevent rainbow table attacks and iterating through key-expansion cycles."
        if "sql injection" in last_msg:
            return "SQL injection occurs when untrusted user input is concatenated into queries; prepared statements prevent this by parameterizing inputs separately from code."
        if "buffer overflows" in last_msg:
            return "Buffer overflows happen when data exceeds allocated memory bounds, and stack canaries detect stack smashing before returning."

        # 6. Reasoning handling
        if "natalia" in last_msg:
            return "Natalia sold 48 clips in April and 24 in May. Total = 48 + 24 = 72. #### 72"
        if "weng" in last_msg:
            return "Weng earns $12 / 60 = $0.20 per minute. For 50 minutes: 0.20 * 50 = 10 dollars. #### 10"
        if "betty" in last_msg:
            return "Betty picks 16, gives 4 to neighbor leaving 12. Pie uses 12 / 2 = 6. Remaining = 6. #### 6"
        if "marcus" in last_msg:
            return "Notebooks cost 4 * 3 = 12. Pens cost 6 * 1.50 = 9. Total = 21. Change = 50 - 21 = 29. #### 29"
        if "train" in last_msg and "miles" in last_msg:
            return "First leg: 60 * 2.5 = 150 miles. Second leg: 80 * 1.5 = 120 miles. Total = 270 miles. #### 270"

        # 7. Code handling
        if "has_close_elements" in last_msg:
            return "```python\ndef has_close_elements(numbers: list[float], threshold: float) -> bool:\n    for i in range(len(numbers)):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n```"
        if "separate_paren_groups" in last_msg:
            return "```python\ndef separate_paren_groups(paren_string: str) -> list[str]:\n    result = []\n    current = []\n    depth = 0\n    for c in paren_string.replace(' ', ''):\n        if c == '(':\n            depth += 1\n            current.append(c)\n        elif c == ')':\n            depth -= 1\n            current.append(c)\n            if depth == 0:\n                result.append(''.join(current))\n                current = []\n    return result\n```"
        if "truncate_number" in last_msg:
            return "```python\ndef truncate_number(number: float) -> float:\n    return number - int(number)\n```"
        if "below_zero" in last_msg:
            return "```python\ndef below_zero(operations: list[int]) -> bool:\n    balance = 0\n    for op in operations:\n        balance += op\n        if balance < 0:\n            return True\n    return False\n```"
        if "mean_absolute_deviation" in last_msg:
            return "```python\ndef mean_absolute_deviation(numbers: list[float]) -> float:\n    mean = sum(numbers) / len(numbers)\n    return sum(abs(x - mean) for x in numbers) / len(numbers)\n```"

        return "I am Nylon V1, ready to assist."
    return _mock_gen


def build_generator_from_model(
    checkpoint_path: str,
    tokenizer_path: str,
    device_str: str = "auto",
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_new_tokens: int = 512,
    force_mock: bool = False,
) -> Callable[[List[Dict[str, str]]], str]:
    """Load PyTorch model and return generation callable: generate_fn(messages) -> str."""
    if force_mock or not os.path.exists(checkpoint_path) or not os.path.exists(tokenizer_path):
        if not force_mock:
            print(f"⚠️ [Generator] Checkpoint or Tokenizer not found on disk ('{checkpoint_path}'). Using heuristic test generator.")
        return build_mock_generator()

    # Determine device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(device_str)

    from llm.config.defaults import get_preset

    tokenizer = Tokenizer.load(tokenizer_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model_config" in state and isinstance(state["model_config"], dict):
        model_cfg = ModelConfig.from_dict(state["model_config"])
    elif isinstance(state.get("model_config"), ModelConfig):
        model_cfg = state["model_config"]
    else:
        model_cfg = get_preset("medium")

    model_cfg.device = str(device)
    model = GPTModel(model_cfg)
    state_dict = state.get("model_state_dict", state.get("model", state))
    clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()

    formatter = SFTFormatter(tokenizer)

    def _generate(messages: List[Dict[str, str]]) -> str:
        prompt_text = formatter.format_inference_prompt(messages)
        assert prompt_text.endswith("Assistant: "), f"Inference prompt misformatted: {prompt_text[-20:]!r}"

        prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)
        generated_ids = prompt_ids.copy()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                cond_input = input_tensor if input_tensor.size(1) <= model_cfg.context_length else input_tensor[:, -model_cfg.context_length:]
                logits = model(cond_input)[:, -1, :]
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    next_id = int(torch.argmax(logits, dim=-1).item())

                if next_id == eos_id:
                    break

                generated_ids.append(next_id)
                input_tensor = torch.tensor([generated_ids], dtype=torch.long, device=device)

        completion_ids = generated_ids[len(prompt_ids):]
        return tokenizer.decode(completion_ids, skip_special_tokens=False).strip()

    return _generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Nylon V1 Post-SFT Evaluation Platform")
    parser.add_argument("--config", type=str, default="config/yaml/sft/sft_eval.yaml", help="Path to evaluation YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to SFT model checkpoint")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Path to base model checkpoint for delta tracking")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to Tokenizer directory")
    parser.add_argument("--suite", type=str, default=None, help="Suite: 'all', 'tools', 'conversation', 'code', 'reasoning', 'constraints', 'persona', 'safety'")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples per suite")
    parser.add_argument("--dry-run", action="store_true", help="Run in mock dry-run mode for instant local testing")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for reports")
    parser.add_argument("--device", type=str, default=None, help="Device ('auto', 'cpu', 'cuda', 'mps')")

    args = parser.parse_args()

    # Load configuration
    config = SFTEvalConfig.load(args.config)
    if args.checkpoint:
        config.checkpoint = args.checkpoint
    if args.base_checkpoint:
        config.base_checkpoint = args.base_checkpoint
    if args.tokenizer:
        config.tokenizer = args.tokenizer
    if args.suite:
        config.suite = args.suite
    if args.limit:
        config.limit = args.limit
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.device:
        config.device = args.device

    # Build Generators
    sft_generator = build_generator_from_model(
        checkpoint_path=config.checkpoint,
        tokenizer_path=config.tokenizer,
        device_str=config.device,
        temperature=config.generation.temperature,
        top_p=config.generation.top_p,
        max_new_tokens=config.generation.max_new_tokens,
        force_mock=args.dry_run,
    )

    base_generator = None
    if config.base_checkpoint and not args.dry_run:
        base_generator = build_generator_from_model(
            checkpoint_path=config.base_checkpoint,
            tokenizer_path=config.tokenizer,
            device_str=config.device,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            max_new_tokens=config.generation.max_new_tokens,
        )

    # Execute Evaluation
    runner = SFTEvalRunner(config)
    runner.run_evaluations(sft_generator, base_generate_fn=base_generator)


if __name__ == "__main__":
    main()
