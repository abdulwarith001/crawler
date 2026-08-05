#!/usr/bin/env python3
"""
CLI Layer Normalization Inspector & Profiler tool.

Usage example:
    python inspect_layernorm.py --preset tiny --batch-size 4 --context-length 16
    python inspect_layernorm.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.normalization.benchmark import LayerNormBenchmark
from llm.normalization.layer_norm import GPTLayerNorm
from llm.normalization.statistics import LayerNormStatistics


def print_layernorm_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    norm = GPTLayerNorm(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    norm = norm.to(device)

    # Generate dummy input activation tensor (B, L, d_model) with non-zero mean and std
    input_tensor = torch.randn(batch_size, context_length, model_config.embedding_dim, dtype=torch.float32, device=device) * 10.0 + 5.0
    output_tensor = norm(input_tensor)

    stats = LayerNormStatistics.compute(norm, input_tensor=input_tensor)

    print("\n==================================================")
    print("           LAYER NORMALIZATION REPORT             ")
    print("==================================================")
    print(f"Architecture Preset : {preset_name}")
    print(f"Embedding Dim (d)   : {stats['embedding_dim']}")
    print(f"Gamma Weight Shape  : {tuple(norm.weight.shape)}")
    print(f"Beta Bias Shape     : {tuple(norm.bias.shape) if norm.bias is not None else 'None'}")
    print(f"Total Parameters    : {stats['total_parameters']:,}")
    print(f"Trainable Params    : {stats['trainable_parameters']:,}")
    print(f"Memory Footprint    : {stats['memory_usage_mb']} MB")
    print("--------------------------------------------------")
    print("            PARAMETER DIAGNOSTICS                 ")
    print("--------------------------------------------------")
    print(f"Gamma Mean (scale)  : {stats.get('gamma_mean', 'N/A')}")
    print(f"Gamma Std           : {stats.get('gamma_std', 'N/A')}")
    print(f"Beta Mean (shift)   : {stats.get('beta_mean', 'N/A')}")
    print(f"Beta Std            : {stats.get('beta_std', 'N/A')}")
    print("--------------------------------------------------")
    print("               FORWARD PASS OUTPUT                ")
    print("--------------------------------------------------")
    print(f"Input Shape (x)     : {tuple(input_tensor.shape)}")
    print(f"Input Mean / Std    : mu = {stats['input_mean']}, std = {stats['input_std']}")
    print(f"Output Shape (y)    : {tuple(output_tensor.shape)}")
    print(f"Output Mean / Std   : mu = {stats['output_mean']} (≈0.0), std = {stats['output_std']} (≈1.0)")
    print(f"Execution Device    : {output_tensor.device}")
    print(f"Output Dtype        : {output_tensor.dtype}")
    print("==================================================")
    print("\nSample Output Vector Preview (Row #0, Token #0, First 8 Dims):")
    print(output_tensor[0, 0, :8].cpu().tolist())

    if benchmark:
        print("\nRunning LayerNorm Throughput Benchmark (100 batches)...")
        bm = LayerNormBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
        )
        print("\n==================================================")
        print("          LAYERNORM BENCHMARK REPORT              ")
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
    parser = argparse.ArgumentParser(description="CLI Layer Normalization Inspector & Profiler")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_layernorm_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
