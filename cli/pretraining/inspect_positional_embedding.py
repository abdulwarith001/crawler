#!/usr/bin/env python3
"""
CLI Positional & Input Embedding Inspector tool.

Usage example:
    python inspect_positional_embedding.py --preset tiny --batch-size 4 --context-length 16
    python inspect_positional_embedding.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.positional_embedding.benchmark import PositionalBenchmark
from llm.positional_embedding.input_embedding import InputEmbedding
from llm.positional_embedding.position_generator import PositionGenerator
from llm.positional_embedding.statistics import PositionalStatistics


def print_positional_embedding_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    init_scheme: str = "normal",
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    input_embedding = InputEmbedding(model_config, init_scheme=init_scheme)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    input_embedding = input_embedding.to(device)

    pos_stats = PositionalStatistics.compute(input_embedding.positional_embedding)

    # Generate dummy input token IDs batch (B, L)
    input_ids = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
    position_ids = PositionGenerator.from_tensor(input_ids)
    output = input_embedding(input_ids, position_ids)

    print("\n==================================================")
    print("           POSITIONAL EMBEDDING REPORT            ")
    print("==================================================")
    print(f"Architecture Preset : {preset_name}")
    print(f"Context Length (L)  : {pos_stats['context_length']}")
    print(f"Embedding Dim (d)   : {pos_stats['embedding_dim']}")
    print(f"Weight Matrix Shape : ({pos_stats['context_length']}, {pos_stats['embedding_dim']})")
    print(f"Total Parameters    : {pos_stats['total_parameters']:,}")
    print(f"Trainable Params    : {pos_stats['trainable_parameters']:,}")
    print(f"Memory Footprint    : {pos_stats['memory_usage_mb']} MB")
    print(f"Initialization      : {init_scheme.upper()}")
    print("--------------------------------------------------")
    print("            WEIGHT MATRIX DIAGNOSTICS             ")
    print("--------------------------------------------------")
    print(f"Weight Mean         : {pos_stats['weight_mean']}")
    print(f"Weight Std          : {pos_stats['weight_std']}")
    print(f"Weight Range        : [{pos_stats['weight_min']}, {pos_stats['weight_max']}]")
    print(f"L2 Norm             : {pos_stats['l2_norm']:,}")
    print("--------------------------------------------------")
    print("          COMBINED INPUT EMBEDDING OUTPUT         ")
    print("--------------------------------------------------")
    print(f"Token Input Shape   : {tuple(input_ids.shape)}")
    print(f"Position Input Shape: {tuple(position_ids.shape)}")
    print(f"Output Shape (y)    : {tuple(output.shape)} (Token + Positional)")
    print(f"Execution Device    : {output.device}")
    print(f"Output Dtype        : {output.dtype}")
    print("==================================================")
    print("\nSample Position IDs (Row #0):")
    print(position_ids[0].cpu().tolist())
    print("\nSample Combined Embedding Vector Preview (Row #0, Token #0, First 8 Dims):")
    print(output[0, 0, :8].cpu().tolist())

    if benchmark:
        print("\nRunning Input Embedding Throughput Benchmark (100 batches)...")
        bm = PositionalBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
            init_scheme=init_scheme,
        )
        print("\n==================================================")
        print("          EMBEDDING BENCHMARK REPORT              ")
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
    parser = argparse.ArgumentParser(description="CLI Positional & Input Embedding Inspector")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--init-scheme", type=str, default="normal", help="Initialization scheme ('normal', 'uniform', 'xavier_uniform')")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_positional_embedding_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        init_scheme=args.init_scheme,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
