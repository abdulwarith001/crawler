#!/usr/bin/env python3
"""
CLI Config Inspector tool for inspecting GPT Model Configurations, presets, parameter math, and VRAM footprints.

Usage example:
    python inspect_config.py --preset tiny
    python inspect_config.py --preset small --batch-size 32
"""

import argparse
import json
import sys
from typing import List, Optional

from llm.config.defaults import get_preset
from llm.config.exceptions import ConfigError
from llm.config.model_config import ModelConfig
from llm.config.validation import validate_model_config


def print_config_report(config: ModelConfig, batch_size: int = 32) -> None:
    """
    Print Phase 10 MODEL CONFIG REPORT.
    """
    params = config.estimate_parameters()
    vram = config.estimate_vram_mb(batch_size=batch_size)

    total_m = round(params["total_parameters"] / 1e6, 2)

    print("\n==================================================")
    print("                MODEL CONFIG REPORT               ")
    print("==================================================")
    print(f"Vocabulary Size     : {config.vocab_size:,}")
    print(f"Context Length (L)  : {config.context_length}")
    print(f"Embedding Dim (d)   : {config.embedding_dim}")
    print(f"Attention Heads (h) : {config.num_heads}")
    print(f"Head Dim (d_k)      : {config.head_dim}")
    print(f"Transformer Layers  : {config.num_layers}")
    print(f"MLP Hidden Dim      : {config.mlp_hidden_dim}")
    print(f"Dropout Rate        : {config.dropout}")
    print(f"Activation Func     : {config.activation}")
    print(f"Weight Tying        : {config.tie_embeddings}")
    print(f"Precision Dtype     : {config.dtype}")
    print(f"Device Target       : {config.device}")
    print("--------------------------------------------------")
    print("            PARAMETER & MEMORY MATH               ")
    print("--------------------------------------------------")
    print(f"Token Embeddings    : {params['token_embeddings']:,} params")
    print(f"Position Embeddings : {params['position_embeddings']:,} params")
    print(f"Params / Trans Layer: {params['params_per_layer']:,} params")
    print(f"Total Parameters    : {params['total_parameters']:,} ({total_m} Million)")
    print("--------------------------------------------------")
    print(f"Model Weights VRAM  : {vram['model_weights_vram_mb']:,} MB")
    print(f"Optimizer VRAM      : {vram['optimizer_vram_mb']:,} MB (AdamW 32-bit)")
    print(f"Activation VRAM     : {vram['activation_vram_mb']:,} MB (batch_size={batch_size})")
    print(f"Est. Training VRAM  : {vram['estimated_training_vram_mb']:,} MB ({round(vram['estimated_training_vram_mb']/1024, 2)} GB)")
    print(f"Est. Inference VRAM : {vram['estimated_inference_vram_mb']:,} MB")
    print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI GPT Model Config Inspector & Parameter Estimator"
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default="small",
        help="Architecture preset ('tiny', 'small', 'base', 'large') (default: small)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Vocabulary size (default: 32000)",
    )
    parser.add_argument(
        "--context-length",
        "-l",
        type=int,
        default=512,
        help="Context length sequence length L (default: 512)",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=32,
        help="Batch size for VRAM estimation (default: 32)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save configuration to JSON file path",
    )

    args = parser.parse_args(args_list)

    try:
        config = get_preset(
            name=args.preset,
            vocab_size=args.vocab_size,
            context_length=args.context_length,
        )
        validate_model_config(config)

        print_config_report(config, batch_size=args.batch_size)

        if args.save:
            config.save(args.save)
            print(f"✓ ModelConfig saved to '{args.save}'")

    except ConfigError as e:
        print(f"Configuration Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
