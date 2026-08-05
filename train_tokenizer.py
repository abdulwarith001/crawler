#!/usr/bin/env python3
"""
CLI script for training the production-quality BPE Tokenizer Engine.

Usage example:
    python train_tokenizer.py \
        --input output/dev-to.corpus.txt \
        --vocab-size 32000 \
        --output models/tokenizer \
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
        required=True,
        help="Path to input raw text corpus file (e.g. output/dev-to.corpus.txt)",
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

    if not os.path.exists(args.input):
        print(f"Error: Input corpus file '{args.input}' not found.", file=sys.stderr)
        return 1

    print("=================================================================")
    print("      Production BPE Tokenizer Training Engine (Python 3.12)    ")
    print("=================================================================")
    print(f"Corpus Input Path  : {args.input}")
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
    stats = tokenizer.train(args.input, verbose=args.verbose)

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
