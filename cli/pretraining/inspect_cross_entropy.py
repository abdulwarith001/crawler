#!/usr/bin/env python3
"""
CLI GPT Cross Entropy Loss Inspector & Prediction Visualizer tool.

Usage example:
    python inspect_cross_entropy.py --preset tiny --batch-size 4 --context-length 16 --label-smoothing 0.0
    python inspect_cross_entropy.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.benchmark import LossBenchmark
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.loss.label_shift import LabelShifter
from llm.loss.statistics import GPTLossStatistics


def print_cross_entropy_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    model = GPTModel(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    model = model.to(device)
    loss_fn = GPTCrossEntropyLoss(
        config=model_config,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    ).to(device)

    # Generate dummy input token IDs and target token IDs (B, L)
    input_ids = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
    targets = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)

    # Pass 1: Forward pass through GPT model to generate logits (B, L, V)
    logits = model(input_ids)

    # Pass 2: Label shifting for next-token prediction
    shift_logits, shift_targets = LabelShifter.shift(logits, targets)

    # Pass 3: Compute scalar loss
    loss = loss_fn(logits, targets)

    stats = GPTLossStatistics.compute(
        loss_tensor=loss,
        targets=shift_targets,
        ignore_index=ignore_index,
    )

    print("\n==================================================")
    print("          CROSS ENTROPY LOSS REPORT               ")
    print("==================================================")
    print(f"Architecture Preset   : {preset_name}")
    print(f"Vocabulary Size (V)   : {model_config.vocab_size:,}")
    print(f"Batch Size (B)        : {batch_size}")
    print(f"Context Length (L)    : {context_length}")
    print(f"Reduction Mode        : {loss_fn.config.reduction.upper()}")
    print(f"Ignore Index          : {ignore_index}")
    print(f"Label Smoothing       : {label_smoothing}")
    print("--------------------------------------------------")
    print("             TENSOR SHAPE PIPELINE                ")
    print("--------------------------------------------------")
    print(f"Input Logits Shape    : {tuple(logits.shape)}")
    print(f"Target Token IDs      : {tuple(targets.shape)}")
    print(f"Shifted Logits (L-1)  : {tuple(shift_logits.shape)}")
    print(f"Shifted Targets (L-1) : {tuple(shift_targets.shape)}")
    print(f"Flattened Logits      : ({batch_size * (context_length - 1)}, {model_config.vocab_size})")
    print(f"Flattened Targets     : ({batch_size * (context_length - 1)},)")
    print("--------------------------------------------------")
    print("               LOSS & METRICS                     ")
    print("--------------------------------------------------")
    print(f"Cross Entropy Loss    : {stats['loss']}")
    print(f"Model Perplexity      : {stats['perplexity']}")
    print(f"Average Token Loss    : {stats['average_token_loss']}")
    print(f"Valid Target Tokens   : {stats['valid_tokens']:,}")
    print(f"Ignored Tokens        : {stats['ignored_tokens']:,}")
    print(f"Execution Device      : {logits.device}")
    print(f"Logits Dtype          : {logits.dtype}")
    print("==================================================")
    
    print("\n--------------------------------------------------")
    print("         SAMPLE NEXT-TOKEN PREDICTION ANALYSIS    ")
    print("--------------------------------------------------")
    probs = F.softmax(shift_logits[0, 0], dim=-1)
    pred_token_id = int(torch.argmax(probs).item())
    target_token_id = int(shift_targets[0, 0].item())
    pred_prob = float(probs[pred_token_id].item())
    target_prob = float(probs[target_token_id].item())
    nll = -float(torch.log(probs[target_token_id] + 1e-12).item())

    print(f"Position #0 Target Token ID : {target_token_id}")
    print(f"Position #0 Predicted ID    : {pred_token_id}")
    print(f"Predicted Token Probability : {pred_prob:.4f}")
    print(f"Target Token Probability    : {target_prob:.4f}")
    print(f"Negative Log Likelihood     : {nll:.4f}")
    print("--------------------------------------------------")

    if benchmark:
        print("\nRunning Loss Throughput Benchmark (100 batches)...")
        bm = LossBenchmark.run(
            vocab_size=model_config.vocab_size,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
            label_smoothing=label_smoothing,
        )
        print("\n==================================================")
        print("          LOSS BENCHMARK REPORT                   ")
        print("==================================================")
        print(f"Device              : {bm['device']}")
        print(f"Batches Processed   : {bm['batches_processed']}")
        print(f"Total Tokens        : {bm['total_tokens']:,}")
        print(f"Elapsed Time        : {bm['elapsed_seconds']} sec")
        print(f"Batches / Second    : {bm['batches_per_second']:,}")
        print(f"Tokens / Second     : {bm['tokens_per_second']:,}")
        print(f"Avg Batch Latency   : {bm['avg_batch_latency_ms']} ms")
        print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Cross Entropy Loss Inspector & Prediction Visualizer")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor (default: 0.0)")
    parser.add_argument("--ignore-index", type=int, default=-100, help="Ignored target token ID (default: -100)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_cross_entropy_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        label_smoothing=args.label_smoothing,
        ignore_index=args.ignore_index,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
