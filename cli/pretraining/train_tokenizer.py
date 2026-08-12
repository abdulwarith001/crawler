#!/usr/bin/env python3
"""
CLI script for training the production-quality BPE Tokenizer Engine.

Usage example:
    python train_tokenizer.py \
        --input output/datasets/txt/train.txt \
        --vocab-size 32000 \
        --output models/v2_multisource/tokenizer \
        --verbose \
        --stats
"""

import argparse
import json
import os
import sys
from typing import List

from llm.tokenizer.config import NormalizerConfig, TokenizerConfig
from llm.tokenizer.tokenizer import Tokenizer


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Production-Quality BPE Tokenizer Training Engine"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to input raw text corpus file (default: output/datasets/txt/train.txt or output/corpus/corpus.jsonl)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="models/tokenizer",
        help="Directory path where tokenizer model artifacts will be saved",
    )
    parser.add_argument(
        "--vocab-size",
        "-v",
        type=int,
        default=32000,
        help="Target vocabulary size (e.g. 32000, 50000, 65536)",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="Convert corpus text to lowercase during normalization",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display detailed training progress and BPE merge logs",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display corpus & vocabulary training statistics summary upon completion",
    )

    args = parser.parse_args(args_list)

    input_path = args.input
    if not input_path:
        default_txt = os.path.join("output", "datasets", "txt", "train.txt")
        default_jsonl = os.path.join("output", "corpus", "corpus.jsonl")
        if os.path.exists(default_txt):
            input_path = default_txt
        elif os.path.exists(default_jsonl):
            input_path = default_jsonl
        else:
            print("Error: No input corpus provided and default paths ('output/datasets/txt/train.txt', 'output/corpus/corpus.jsonl') do not exist.", file=sys.stderr)
            return 1

    if not os.path.exists(input_path):
        print(f"Error: Input corpus file '{input_path}' not found.", file=sys.stderr)
        return 1

    print("=================================================================")
    print("      Production BPE Tokenizer Training Engine (Python 3.12)    ")
    print("=================================================================")
    print(f"Corpus Input Path  : {input_path}")
    print(f"Target Vocab Size  : {args.vocab_size}")
    print(f"Model Output Path  : {args.output}")
    print(f"Normalize Lowercase: {args.lowercase}")
    print("-----------------------------------------------------------------")

    # Construct Config
    norm_config = NormalizerConfig(
        lowercase=args.lowercase,
        unicode_normal_form="NFKC",
        normalize_whitespace=True,
        normalize_quotes=True,
        normalize_punctuation=True,
        preserve_indentation=True,
    )
    tokenizer_config = TokenizerConfig(
        vocab_size=args.vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<mask animate>".replace(" animate", "")],
        normalizer_config=norm_config,
    )

    # Instantiate and Train Tokenizer
    tokenizer = Tokenizer(config=tokenizer_config)
    
    print("\nStarting Corpus Training & BPE Merge Operations...")
    stats = tokenizer.train(input_path, verbose=args.verbose)

    # Save Artifacts
    print(f"\nSaving Tokenizer Model Artifacts to '{args.output}'...")
    tokenizer.save(args.output)

    print("\n✓ Training & Model Serialization Complete!")
    print(f"Generated Artifacts in '{args.output}':")
    print(f"  - {os.path.join(args.output, 'tokenizer.json')}")
    print(f"  - {os.path.join(args.output, 'vocab.json')}")
    print(f"  - {os.path.join(args.output, 'merges.txt')}")
    print(f"  - {os.path.join(args.output, 'metadata.json')}")
    print(f"  - {os.path.join(args.output, 'tokenizer.stats.json')}")

    if args.stats:
        print("\n=================== Corpus & Training Statistics ===================")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print("====================================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
