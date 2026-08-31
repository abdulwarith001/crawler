#!/usr/bin/env python3
"""
CLI GPT Language Model Inspector & Pipeline Visualizer tool.

Usage example:
    python inspect_gpt_model.py --preset tiny --batch-size 4 --context-length 16 --weight-tying
    python inspect_gpt_model.py --preset small --batch-size 32 --benchmark
"""

import argparse
import sys
from typing import List

import torch
from llm.config.defaults import get_preset
from llm.gpt.benchmark import GPTBenchmark
from llm.gpt.model import GPTModel
from llm.gpt.statistics import GPTStatistics


def print_gpt_model_report(
    preset_name: str,
    batch_size: int = 4,
    context_length: int = 16,
    weight_tying: bool = True,
    benchmark: bool = False,
) -> None:
    model_config = get_preset(preset_name, context_length=context_length)
    model_config.tie_embeddings = weight_tying

    model = GPTModel(model_config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    model = model.to(device)

    stats = GPTStatistics.compute(model)

    # Generate dummy input token ID tensor (B, L)
    input_ids = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
    
    # Forward pass returning pipeline trace
    logits, trace = model(input_ids, return_trace=True)

    print("\n==================================================")
    print("           GPT LANGUAGE MODEL REPORT              ")
    print("==================================================")
    print(f"Architecture Preset   : {preset_name}")
    print(f"Vocabulary Size (V)   : {stats['vocab_size']:,}")
    print(f"Context Length (L)    : {stats['context_length']}")
    print(f"Embedding Dim (d)     : {stats['embedding_dim']}")
    print(f"Transformer Layers (N): {stats['num_layers']}")
    print(f"Attention Heads (h)   : {stats['num_heads']} (d_k = {stats['embedding_dim'] // stats['num_heads']})")
    print(f"MLP Hidden Dim (d_mlp): {stats['mlp_hidden_dim']} (4.0x expansion)")
    print(f"Weight Tying          : {stats['weight_tying']} (Verified: {stats['weights_tied_verified']})")
    print("--------------------------------------------------")
    print("            SUBLAYER PARAMETER BREAKDOWN          ")
    print("--------------------------------------------------")
    print(f"Embedding Stack       : {stats['embedding_parameters']:,} params")
    print(f"Transformer Stack (N) : {stats['transformer_parameters']:,} params")
    print(f"Final LayerNorm (ln_f): {stats['ln_f_parameters']:,} params")
    print(f"LM Head Proj          : {stats['lm_head_parameters']:,} params {'(Tied)' if stats['weights_tied_verified'] else ''}")
    print(f"Total Model Parameters: {stats['total_parameters']:,}")
    print(f"Trainable Parameters  : {stats['trainable_parameters']:,}")
    print(f"Memory Footprint      : {stats['memory_usage_mb']} MB (FP32)")
    print("--------------------------------------------------")
    print("             FORWARD PIPELINE TRACE               ")
    print("--------------------------------------------------")
    print(f"Input Token IDs       : {trace['input_ids_shape']}")
    print(f"  ↓ Embedding Stack   : TokenEmbedding + PositionEmbedding + Dropout")
    print(f"Embeddings Output     : {trace['embeddings_shape']}")
    for i in range(min(stats['num_layers'], 3)):
        print(f"  ↓ Decoder Block #{i:02d}  : GPTTransformerBlock #{i:02d}")
        print(f"Block #{i:02d} Output      : {trace[f'block_{i}_shape']}")
    if stats['num_layers'] > 3:
        last_idx = stats['num_layers'] - 1
        print(f"  ... ({stats['num_layers'] - 3} remaining transformer blocks) ...")
        print(f"Block #{last_idx:02d} Output      : {trace[f'block_{last_idx}_shape']}")
    print(f"  ↓ Final LayerNorm   : GPTLayerNorm(x)")
    print(f"ln_f Output           : {trace['ln_f_shape']}")
    print(f"  ↓ LanguageModelHead : Linear(d_model -> vocab_size)")
    print(f"Final Output Logits   : {trace['logits_shape']}")
    print(f"Execution Device      : {logits.device}")
    print(f"Output Dtype          : {logits.dtype}")
    print("==================================================")
    print("\nSample Vocabulary Logits Preview (Row #0, Token #0, First 10 Vocab Scores):")
    sample_scores = logits[0, 0, :10].cpu().tolist()
    print([round(val, 4) for val in sample_scores])

    if benchmark:
        print("\nRunning GPT Model Throughput Benchmark (100 batches)...")
        bm = GPTBenchmark.run(
            config=model_config,
            batch_size=batch_size,
            context_length=context_length,
            num_batches=100,
        )
        print("\n==================================================")
        print("          GPT MODEL BENCHMARK REPORT              ")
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
    parser = argparse.ArgumentParser(description="CLI GPT Language Model Inspector & Visualizer")
    parser.add_argument("--preset", "-p", type=str, default="tiny", help="Preset architecture ('tiny', 'small', 'base', 'large')")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--context-length", "-l", type=int, default=16, help="Context sequence length (default: 16)")
    parser.add_argument("--no-weight-tying", action="store_true", help="Disable weight tying")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")

    args = parser.parse_args(args_list)

    print_gpt_model_report(
        preset_name=args.preset,
        batch_size=args.batch_size,
        context_length=args.context_length,
        weight_tying=not args.no_weight_tying,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
