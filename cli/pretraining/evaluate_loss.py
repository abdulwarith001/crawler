#!/usr/bin/env python3
"""
Fast standalone validation/test Perplexity and Cross-Entropy Loss Evaluator.

Usage:
    PYTHONPATH=. python3 cli/pretraining/evaluate_loss.py \
        --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
        --dataset data/v2/validation.bin \
        --context-length 2048 \
        --batch-size 4
"""

import argparse
import math
import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import time
import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.dataset.dataset import GPTDataset


def evaluate_dataset_loss(
    model: torch.nn.Module,
    dataset_path: str,
    context_length: int = 2048,
    batch_size: int = 4,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    max_batches: int = None,
) -> dict:
    """
    Evaluates exact Cross-Entropy loss and Perplexity over a binary token dataset.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file '{dataset_path}' does not exist.")

    dataset = GPTDataset(
        file_path=dataset_path,
        context_length=context_length,
        return_tensors="pt",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_batches = 0
    start_time = time.time()

    print(f"\n[Evaluating] Streaming tokens from '{dataset_path}'...")
    print(f"  • Total samples   : {len(dataset):,}")
    print(f"  • Sequence length : {context_length}")
    print(f"  • Batch size      : {batch_size}")
    print(f"  • Device          : {device}\n")

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32):
                logits = model(inputs)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            total_loss += loss.item() * inputs.numel()
            total_tokens += inputs.numel()
            total_batches += 1

            if (batch_idx + 1) % 50 == 0:
                cur_mean_loss = total_loss / max(1, total_tokens)
                cur_ppl = math.exp(min(cur_mean_loss, 50.0))
                print(f"  └─ Batch {batch_idx + 1:,} | Mean Loss: {cur_mean_loss:.4f} | Perplexity: {cur_ppl:.2f}")

    elapsed = time.time() - start_time
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 100.0))
    tok_per_sec = total_tokens / max(0.001, elapsed)

    return {
        "dataset_path": dataset_path,
        "total_tokens_evaluated": total_tokens,
        "total_batches": total_batches,
        "cross_entropy_loss": round(avg_loss, 4),
        "perplexity": round(ppl, 2),
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": round(tok_per_sec, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Checkpoint Loss and Perplexity on Binary Splits")
    parser.add_argument("--checkpoint", "-c", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--dataset", "-d", type=str, default="data/v2/validation.bin", help="Path to .bin dataset split")
    parser.add_argument("--context-length", "-l", type=int, default=2048, help="Context length (default: 2048)")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Evaluation batch size (default: 4)")
    parser.add_argument("--max-batches", "-m", type=int, default=None, help="Optional max batches to evaluate")

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint '{args.checkpoint}' not found.", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    print("=================================================================")
    print("         GPT Model Perplexity & Loss Evaluation Engine          ")
    print("=================================================================")
    print(f"Checkpoint Path : {args.checkpoint}")
    print(f"Dataset Path    : {args.dataset}")
    print(f"Device          : {device}")
    print("=================================================================")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Extract model_config or fallback to preset
    model_config = None
    if isinstance(checkpoint, dict) and "model_config" in checkpoint:
        ckpt_mc = checkpoint["model_config"]
        if hasattr(ckpt_mc, "vocab_size"):
            model_config = ckpt_mc
        elif isinstance(ckpt_mc, dict):
            from llm.config.model_config import ModelConfig
            try:
                model_config = ModelConfig.from_dict(ckpt_mc)
            except Exception:
                pass

    if model_config is None:
        ckpt_name = os.path.basename(args.checkpoint).lower()
        preset = "medium" if ("medium" in ckpt_name or "base" in ckpt_name) else "small" if "small" in ckpt_name else "tiny"
        model_config = get_preset(preset, vocab_size=32768, context_length=args.context_length)

    model = GPTModel(model_config).to(device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict)
    model.eval()

    results = evaluate_dataset_loss(
        model=model,
        dataset_path=args.dataset,
        context_length=args.context_length,
        batch_size=args.batch_size,
        device=device,
        max_batches=args.max_batches,
    )

    print("\n=================================================================")
    print("                    FINAL EVALUATION RESULTS                    ")
    print("=================================================================")
    print(f"  • Cross-Entropy Loss   : {results['cross_entropy_loss']:.4f}")
    print(f"  • Perplexity (PPL)     : {results['perplexity']:.2f}")
    print(f"  • Evaluated Tokens     : {results['total_tokens_evaluated']:,}")
    print(f"  • Evaluation Speed     : {results['tokens_per_second']:,} tokens/sec")
    print(f"  • Total Time           : {results['elapsed_seconds']:.2f}s")
    print("=================================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
