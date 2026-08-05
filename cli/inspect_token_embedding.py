#!/usr/bin/env python3
"""
CLI Token Embedding Inspector & Profiler tool.

Usage example:
    python inspect_token_embedding.py --preset tiny --batch-size 4 --context-length 16
    python inspect_token_embedding.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.embedding.benchmark import EmbeddingBenchmark
from llm.embedding.embedding_statistics import EmbeddingStatistics
from llm.embedding.token_embedding import TokenEmbedding


def print_token_embedding_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    init_scheme: str = "normal",
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    embedding = TokenEmbedding(model_config, init_scheme=init_scheme)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    embedding = embedding.to(device)

    stats = EmbeddingStatistics.compute(embedding)

    # Generate dummy input token IDs batch (B, L)
    input_ids = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
    output = embedding(input_ids)

    print("\n==================================================")
    print("              TOKEN EMBEDDING REPORT              ")
    print("==================================================")
    print(f"Architecture Preset : {preset_name}")
    print(f"Vocabulary Size     : {stats['vocab_size']:,}")
    print(f"Embedding Dim (d)   : {stats['embedding_dim']}")
    print(f"Total Parameters    : {stats['total_parameters']:,}")
    print(f"Trainable Params    : {stats['trainable_parameters']:,}")
    print(f"Memory Footprint    : {stats['memory_usage_mb']} MB")
    print(f"Initialization      : {init_scheme.upper()}")
    print("--------------------------------------------------")
    print("            WEIGHT MATRIX DIAGNOSTICS             ")
    print("--------------------------------------------------")
    print(f"Weight Mean         : {stats['weight_mean']}")
    print(f"Weight Std          : {stats['weight_std']}")
    print(f"Weight Range        : [{stats['weight_min']}, {stats['weight_max']}]")
    print(f"L2 Norm             : {stats['l2_norm']:,}")
    print("--------------------------------------------------")
    print("               FORWARD PASS OUTPUT                ")
    print("--------------------------------------------------")
    print(f"Input Shape (x)     : {tuple(input_ids.shape)}")
    print(f"Output Shape (y)    : {tuple(output.shape)}")
    print(f"Execution Device    : {output.device}")
    print(f"Output Dtype        : {output.dtype}")
    print("==================================================")
    print("\nSample Input Token IDs (Row #0):")
    print(input_ids[0].cpu().tolist())
    print("\nSample Output Vector Preview (Row #0, Token #0, First 8 Dims):")
    print(output[0, 0, :8].cpu().tolist())

    if benchmark:
        print("\nRunning Embedding Throughput Benchmark (100 batches)...")
        bm = EmbeddingBenchmark.run(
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
    parser = argparse.ArgumentParser(description="CLI Token Embedding Inspector & Profiler")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--init-scheme", type=str, default="normal", help="Initialization scheme ('normal', 'uniform', 'xavier_uniform')")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_token_embedding_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        init_scheme=args.init_scheme,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
