#!/usr/bin/env python3
"""
CLI GPT Transformer Decoder Block Inspector & Pipeline Visualizer tool.

Usage example:
    python inspect_transformer_block.py --preset tiny --batch-size 4 --context-length 16
    python inspect_transformer_block.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.transformer.benchmark import TransformerBlockBenchmark
from llm.transformer.block_statistics import TransformerBlockStatistics
from llm.transformer.transformer_block import GPTTransformerBlock


def print_transformer_block_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    block = GPTTransformerBlock(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    block = block.to(device)

    stats = TransformerBlockStatistics.compute(block)

    # Generate dummy input activation tensor (B, L, d_model)
    input_tensor = torch.randn(batch_size, context_length, model_config.embedding_dim, dtype=torch.float32, device=device)
    
    # Forward pass returning pipeline trace
    output_tensor, trace = block(input_tensor, return_trace=True)

    print("\n==================================================")
    print("         GPT TRANSFORMER DECODER BLOCK REPORT     ")
    print("==================================================")
    print(f"Architecture Preset   : {preset_name}")
    print(f"Embedding Dim (d)     : {stats['embedding_dim']}")
    print(f"Num Heads (h)         : {stats['num_heads']}")
    print(f"Head Dim (d_k)        : {stats['head_dim']}")
    print(f"MLP Hidden Dim (d_mlp): {stats['mlp_hidden_dim']} (4.0x expansion)")
    print(f"LayerNorm Count       : {stats['num_layernorms']} (Pre-LayerNorm)")
    print(f"Residual Connections  : {stats['num_residual_connections']} (Identity x + f(x))")
    print("--------------------------------------------------")
    print("            SUBLAYER PARAMETER BREAKDOWN          ")
    print("--------------------------------------------------")
    print(f"Attention Sublayer    : {stats['attention_parameters']:,} params")
    print(f"FeedForward Sublayer  : {stats['mlp_parameters']:,} params")
    print(f"LayerNorm Sublayers   : {stats['layernorm_parameters']:,} params")
    print(f"Total Block Parameters: {stats['total_parameters']:,}")
    print(f"Memory Footprint      : {stats['memory_usage_mb']} MB")
    print("--------------------------------------------------")
    print("             FORWARD PIPELINE TRACE               ")
    print("--------------------------------------------------")
    print(f"Input Activations (x) : {trace['input_shape']}")
    print(f"  ↓ Sublayer 1 Pre-LN : GPTLayerNorm(x)")
    print(f"LN1 Output            : {trace['ln_1_shape']}")
    print(f"  ↓ Causal Self-Attn  : MultiHeadCausalSelfAttention(LN1(x))")
    print(f"Attn Output           : {trace['attn_shape']}")
    print(f"  ↓ Residual Add 1    : x = x + Attn(LN1(x))")
    print(f"Residual 1 Output     : {trace['residual_1_shape']}")
    print(f"  ↓ Sublayer 2 Pre-LN : GPTLayerNorm(x)")
    print(f"LN2 Output            : {trace['ln_2_shape']}")
    print(f"  ↓ Feed Forward MLP  : FeedForward(LN2(x))")
    print(f"MLP Output            : {trace['mlp_shape']}")
    print(f"  ↓ Residual Add 2    : x = x + MLP(LN2(x))")
    print(f"Final Block Output (y): {trace['output_shape']}")
    print(f"Execution Device      : {output_tensor.device}")
    print(f"Output Dtype          : {output_tensor.dtype}")
    print("==================================================")
    print("\nSample Output Vector Preview (Row #0, Token #0, First 8 Dims):")
    print(output_tensor[0, 0, :8].cpu().tolist())

    if benchmark:
        print("\nRunning Transformer Block Throughput Benchmark (100 batches)...")
        bm = TransformerBlockBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
        )
        print("\n==================================================")
        print("       TRANSFORMER BLOCK BENCHMARK REPORT         ")
        print("==================================================")
        print(f"Device              : {bm['device']}")
        print(f"Batches Processed   : {bm['batches_processed']}")
        print(f"Total Tokens        : {bm['total_tokens']:,}")
        print(f"Elapsed Time        : {bm['elapsed_seconds']} sec")
        print(f"Batches / Second    : {bm['batches_per_second']:,}")
        print(f"Tokens / Second     : {bm['tokens_per_second']:,}")
        print(f"Avg Batch Latency   : {bm['avg_batch_latency_ms']} ms")
        print(f"Estimated GFLOPs    : {bm['estimated_gflops']} GFLOPs/sec")
        print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Transformer Decoder Block Inspector & Profiler")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_transformer_block_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
