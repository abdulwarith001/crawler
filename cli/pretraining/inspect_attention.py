#!/usr/bin/env python3
"""
CLI Multi-Head Causal Self-Attention Inspector & Visualizer tool.

Usage example:
    python inspect_attention.py --preset tiny --batch-size 4 --context-length 16 --show-mask --show-heads
    python inspect_attention.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.attention.benchmark import AttentionBenchmark
from llm.attention.causal_mask import CausalMask
from llm.attention.head_splitter import HeadSplitter
from llm.attention.multi_head_attention import CausalSelfAttention
from llm.attention.statistics import AttentionStatistics
from llm.config.defaults import get_preset


def print_attention_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    show_mask: bool = False,
    show_heads: bool = False,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    attn = CausalSelfAttention(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    attn = attn.to(device)

    stats = AttentionStatistics.compute(attn)

    # Generate dummy input activation tensor (B, L, d_model)
    input_tensor = torch.randn(batch_size, context_length, model_config.embedding_dim, dtype=torch.float32, device=device)
    
    # Forward pass returning attention weights
    output_tensor, attn_weights = attn(input_tensor, return_attn_weights=True)

    # Trace intermediate shapes
    q, k, v = attn.qkv_proj(input_tensor)
    q_heads = HeadSplitter.split(q, model_config.num_heads)

    print("\n==================================================")
    print("        MULTI-HEAD CAUSAL SELF-ATTENTION REPORT   ")
    print("==================================================")
    print(f"Architecture Preset : {preset_name}")
    print(f"Embedding Dim (d)   : {stats['embedding_dim']}")
    print(f"Num Heads (h)       : {stats['num_heads']}")
    print(f"Head Dim (d_k)      : {stats['head_dim']}")
    print(f"Fused QKV Projection: {attn.qkv_proj.fused}")
    print(f"QKV Parameters      : {stats['qkv_parameters']:,}")
    print(f"Output Proj Params  : {stats['c_proj_parameters']:,}")
    print(f"Total Parameters    : {stats['total_parameters']:,}")
    print(f"Memory Footprint    : {stats['memory_usage_mb']} MB")
    print("--------------------------------------------------")
    print("            WEIGHT MATRIX DIAGNOSTICS             ")
    print("--------------------------------------------------")
    print(f"QKV Weight Mean/Std : mu = {stats.get('qkv_weight_mean', 'N/A')}, std = {stats.get('qkv_weight_std', 'N/A')}")
    print(f"Output Proj Mean/Std: mu = {stats['c_proj_weight_mean']}, std = {stats['c_proj_weight_std']}")
    print("--------------------------------------------------")
    print("             ACTIVATION SHAPE PIPELINE            ")
    print("--------------------------------------------------")
    print(f"Input Tensor (x)    : {tuple(input_tensor.shape)}")
    print(f"  ↓ QKV Projection  : (d_model -> 3 * d_model)")
    print(f"Q, K, V Tensors     : {tuple(q.shape)} each")
    print(f"  ↓ Split Heads     : (B, L, d_model) -> (B, h, L, d_k)")
    print(f"4D Head Tensors     : {tuple(q_heads.shape)}")
    print(f"  ↓ Scaled Dot Prod : Q @ K^T / sqrt(d_k)")
    print(f"Attn Scores Shape   : ({batch_size}, {model_config.num_heads}, {context_length}, {context_length})")
    print(f"  ↓ Causal Mask & Softmax (Sum = {float(attn_weights[0, 0, 0].sum().cpu().item()):.4f})")
    print(f"Attn Weights Shape  : {tuple(attn_weights.shape)}")
    print(f"  ↓ Context @ V     : Attn @ V -> (B, h, L, d_k)")
    print(f"  ↓ Merge Heads     : (B, h, L, d_k) -> (B, L, d_model)")
    print(f"  ↓ Output Linear   : Linear(d_model -> d_model)")
    print(f"Final Output (y)    : {tuple(output_tensor.shape)}")
    print(f"Execution Device    : {output_tensor.device}")
    print(f"Output Dtype        : {output_tensor.dtype}")
    print("==================================================")

    if show_mask:
        print("\n--------------------------------------------------")
        print("         CAUSAL MASK MATRIX PREVIEW (L x L)       ")
        print("--------------------------------------------------")
        mask = CausalMask.generate(context_length, device=device)
        mask_2d = mask[0, 0].int().cpu().tolist()
        for row in mask_2d:
            print(" ".join(str(val) for val in row))
        print("Legend: 1 = Attend Allowed (j <= i), 0 = Masked (-inf, j > i)")

    if show_heads:
        print("\n--------------------------------------------------")
        print("    ATTENTION WEIGHT MATRIX PREVIEW (Head #0, Row #0)")
        print("--------------------------------------------------")
        head_0_row_0 = attn_weights[0, 0, 0].cpu().tolist()
        print([round(val, 4) for val in head_0_row_0])
        print(f"Row Sum Verification: {sum(head_0_row_0):.4f} (Must equal 1.0)")

    if benchmark:
        print("\nRunning Attention Throughput Benchmark (100 batches)...")
        bm = AttentionBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
        )
        print("\n==================================================")
        print("         ATTENTION BENCHMARK REPORT               ")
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
    parser = argparse.ArgumentParser(description="CLI Multi-Head Causal Self-Attention Inspector & Visualizer")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--show-mask", action="store_true", help="Display causal mask matrix preview")
    parser.add_argument("--show-heads", action="store_true", help="Display head attention weights matrix preview")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_attention_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        show_mask=args.show_mask,
        show_heads=args.show_heads,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
