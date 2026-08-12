#!/usr/bin/env python3
"""
CLI Feed Forward Network (MLP) Inspector & Profiler tool.

Usage example:
    python inspect_feedforward.py --preset tiny --batch-size 4 --context-length 16
    python inspect_feedforward.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.feedforward.benchmark import FeedForwardBenchmark
from llm.feedforward.feed_forward import GPTFeedForward
from llm.feedforward.statistics import FeedForwardStatistics


def print_feedforward_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    init_scheme: str = "normal",
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    ffn = GPTFeedForward(model_config, init_scheme=init_scheme)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    ffn = ffn.to(device)

    stats = FeedForwardStatistics.compute(ffn)

    # Generate dummy input activation tensor (B, L, d_model)
    input_tensor = torch.randn(batch_size, context_length, model_config.embedding_dim, dtype=torch.float32, device=device)
    
    # Trace internal intermediate shapes
    hidden_tensor = ffn.fc1(input_tensor)
    activated_tensor = ffn.act(hidden_tensor)
    output_tensor = ffn(input_tensor)

    print("\n==================================================")
    print("           FEED FORWARD NETWORK REPORT            ")
    print("==================================================")
    print(f"Architecture Preset : {preset_name}")
    print(f"Embedding Dim (d)   : {stats['embedding_dim']}")
    print(f"Hidden Dim (d_mlp)  : {stats['mlp_hidden_dim']}")
    print(f"Expansion Ratio     : {stats['expansion_ratio']}x")
    print(f"Activation Func     : {stats['activation_name'].upper()}")
    print(f"Dropout Rate        : {model_config.dropout}")
    print(f"Total Parameters    : {stats['total_parameters']:,}")
    print(f"Trainable Params    : {stats['trainable_parameters']:,}")
    print(f"Memory Footprint    : {stats['memory_usage_mb']} MB")
    print(f"Initialization      : {init_scheme.upper()}")
    print("--------------------------------------------------")
    print("            WEIGHT MATRIX DIAGNOSTICS             ")
    print("--------------------------------------------------")
    print(f"fc1 Weight Mean/Std : mu = {stats['fc1_weight_mean']}, std = {stats['fc1_weight_std']}")
    print(f"fc2 Weight Mean/Std : mu = {stats['fc2_weight_mean']}, std = {stats['fc2_weight_std']}")
    print("--------------------------------------------------")
    print("             ACTIVATION SHAPE PIPELINE            ")
    print("--------------------------------------------------")
    print(f"Input Shape (x)     : {tuple(input_tensor.shape)}")
    print(f"  ↓ Linear Expand   : (d_model -> 4 * d_model)")
    print(f"Hidden Shape (h)    : {tuple(hidden_tensor.shape)}")
    print(f"  ↓ Non-Linear Act  : {stats['activation_name'].upper()}")
    print(f"Activated Shape     : {tuple(activated_tensor.shape)}")
    print(f"  ↓ Linear Contract : (4 * d_model -> d_model)")
    print(f"Output Shape (y)    : {tuple(output_tensor.shape)}")
    print(f"Execution Device    : {output_tensor.device}")
    print(f"Output Dtype        : {output_tensor.dtype}")
    print("==================================================")
    print("\nSample Output Vector Preview (Row #0, Token #0, First 8 Dims):")
    print(output_tensor[0, 0, :8].cpu().tolist())

    if benchmark:
        print("\nRunning FFN Throughput Benchmark (100 batches)...")
        bm = FeedForwardBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
            init_scheme=init_scheme,
        )
        print("\n==================================================")
        print("           FFN BENCHMARK REPORT                   ")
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
    parser = argparse.ArgumentParser(description="CLI Feed Forward Network Inspector & Profiler")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--init-scheme", type=str, default="normal", help="Initialization scheme ('normal', 'uniform', 'xavier_uniform')")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_feedforward_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        init_scheme=args.init_scheme,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
