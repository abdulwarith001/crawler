#!/usr/bin/env python3
"""
CLI GPT AdamW Optimizer Inspector & Profiler tool.

Usage example:
    python inspect_optimizer.py --preset tiny --learning-rate 3e-4 --weight-decay 0.1
    python inspect_optimizer.py --preset small --learning-rate 3e-4 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.optimizer.benchmark import OptimizerBenchmark
from llm.optimizer.statistics import OptimizerStatistics


def print_optimizer_report(
    preset_name: str,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    max_grad_norm: float = 1.0,
    batch_size: int = 4,
    context_length: int = 16,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    model = GPTModel(model_config)
    loss_fn = GPTCrossEntropyLoss(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    model = model.to(device)
    loss_fn = loss_fn.to(device)

    optimizer = GPTAdamW(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
    )

    # Generate dummy input and targets for backward pass to populate gradients
    input_ids = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
    targets = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = loss_fn(logits, targets)
    loss.backward()

    # Clip gradients and capture total 2-norm
    grad_norm = optimizer.clip_gradients(max_norm=max_grad_norm)

    stats = OptimizerStatistics.compute(optimizer, gradient_norm=grad_norm)

    print("\n==================================================")
    print("              ADAMW OPTIMIZER REPORT              ")
    print("==================================================")
    print(f"Architecture Preset   : {preset_name}")
    print(f"Learning Rate (η)     : {stats['learning_rate']}")
    print(f"Weight Decay (λ)      : {stats['weight_decay']}")
    print(f"Betas (β1, β2)        : {stats['betas']}")
    print(f"Epsilon (ε)           : {stats['eps']}")
    print(f"AMSGrad Enabled       : {stats['amsgrad']}")
    print("--------------------------------------------------")
    print("            PARAMETER GROUP BREAKDOWN             ")
    print("--------------------------------------------------")
    print(f"Total Trainable Params: {stats['total_trainable_params']:,}")
    print(f"Decayed Group (2D)    : {stats['decay_group_params']:,} params (λ = {weight_decay})")
    print(f"No-Decay Group (1D)   : {stats['no_decay_group_params']:,} params (λ = 0.0)")
    print("--------------------------------------------------")
    print("           GRADIENT & STATE METRICS               ")
    print("--------------------------------------------------")
    print(f"Gradient Clipping Max : {max_grad_norm}")
    print(f"Global Gradient Norm  : {stats['gradient_norm']}")
    print(f"Average Gradient Abs  : {stats['average_gradient']}")
    print(f"Maximum Gradient Abs  : {stats['maximum_gradient']}")
    print(f"Optimizer State Size  : {stats['optimizer_state_mb']} MB (FP32 RAM)")
    print(f"Execution Device      : {device}")
    print("==================================================")

    # Perform optimizer step
    optimizer.step()
    print("\nSuccessfully executed optimizer.step() parameter update!\n")

    if benchmark:
        print("Running Optimizer Step & Clipping Benchmark (100 steps)...")
        bm = OptimizerBenchmark.run(
            preset_name=preset_name,
            batch_size=batch_size,
            context_length=context_length,
            num_steps=100,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )
        print("\n==================================================")
        print("          OPTIMIZER BENCHMARK REPORT              ")
        print("==================================================")
        print(f"Device              : {bm['device']}")
        print(f"Steps Processed     : {bm['steps_processed']}")
        print(f"Total Parameters    : {bm['total_parameters']:,}")
        print(f"Elapsed Time        : {bm['elapsed_seconds']} sec")
        print(f"Steps / Second      : {bm['steps_per_second']:,}")
        print(f"Params / Second     : {bm['parameters_processed_per_sec']:,}")
        print(f"Avg Step Latency    : {bm['avg_step_latency_ms']} ms")
        print(f"Avg Clip Latency    : {bm['avg_clip_latency_ms']} ms")
        print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT AdamW Optimizer Inspector & Profiler")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--learning-rate", "-lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--weight-decay", "-wd", type=float, default=0.1, help="Weight decay (default: 0.1)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Maximum gradient norm (default: 1.0)")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_optimizer_report(
        preset_name=args.preset,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        batch_size=args.batch_size,
        context_length=args.context_length,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
