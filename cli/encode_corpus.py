#!/usr/bin/env python3
"""
CLI entrypoint for Corpus Encoding Pipeline.

Converts raw text corpus files into binary token datasets (train.bin, validation.bin, metadata.json)
ready for custom GPT language model pre-training.

Usage example:
    python encode_corpus.py \
        --corpus output/datasets/txt/train.txt \
        --tokenizer models/v2_multisource/tokenizer \
        --output data/v2_multisource \
        --train-split 0.95 \
        --seed 42 \
        --verbose \
        --stats
"""

import argparse
import json
import os
import resource
import sys
import time
from typing import Any, Dict, List

from llm.encoder.config import EncoderConfig
from llm.encoder.corpus_encoder import CorpusEncoder
from llm.encoder.exceptions import (
    CorpusEncoderError,
    CorpusNotFoundError,
    InvalidOutputDirectoryError,
    InvalidSplitError,
    TokenizerNotFoundError,
)
from llm.encoder.metadata_generator import MetadataGenerator
from llm.tokenizer.tokenizer import Tokenizer


def get_peak_memory_mb() -> float:
    """Return max RSS memory usage in megabytes."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return round(rusage.ru_maxrss / (1024 * 1024), 2)
    else:
        return round(rusage.ru_maxrss / 1024, 2)


def validate_inputs(corpus_path: str, tokenizer_path: str, output_dir: str, train_split: float) -> None:
    """
    Validate input parameters before launching pipeline.
    """
    if not os.path.exists(corpus_path):
        raise CorpusNotFoundError(f"Input corpus file does not exist: '{corpus_path}'")

    if not os.path.exists(tokenizer_path):
        raise TokenizerNotFoundError(f"Tokenizer directory does not exist: '{tokenizer_path}'")

    tokenizer_file = os.path.join(tokenizer_path, "tokenizer.json")
    vocab_file = os.path.join(tokenizer_path, "vocab.json")
    if not os.path.exists(tokenizer_file) and not os.path.exists(vocab_file):
        raise TokenizerNotFoundError(f"Missing required tokenizer artifacts in '{tokenizer_path}'")

    if not (0.0 < train_split < 1.0):
        raise InvalidSplitError(f"train_split must be between 0.0 and 1.0, got {train_split}")

    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        raise InvalidOutputDirectoryError(f"Cannot create or write to output directory '{output_dir}': {e}")


def print_report(stats: Dict[str, Any], metadata: Dict[str, Any], peak_mem_mb: float) -> None:
    """
    Print Phase 12 Summary Report.
    """
    corpus_size_mb = round(os.path.getsize(stats["corpus_path"]) / (1024 * 1024), 2)
    total_bin_bytes = stats.get("train_binary_bytes", 0) + stats.get("val_binary_bytes", 0)
    total_bin_mb = round(total_bin_bytes / (1024 * 1024), 2)

    print("\n==================================================")
    print("              CORPUS ENCODER REPORT               ")
    print("==================================================")
    print(f"Corpus Size         : {corpus_size_mb:,} MB")
    print(f"Documents           : {stats['total_documents']:,}")
    print(f"Skipped Documents   : {stats['skipped_documents']:,}")
    print(f"Vocabulary Size     : {stats['vocab_size']:,}")
    print(f"Datatype (dtype)    : {stats['dtype']}")
    print(f"Total Tokens        : {stats['total_tokens']:,}")
    print(f"Train Tokens        : {stats['train_tokens']:,} ({(stats['train_tokens']/max(1, stats['total_tokens']))*100:.1f}%)")
    print(f"Validation Tokens   : {stats['val_tokens']:,} ({(stats['val_tokens']/max(1, stats['total_tokens']))*100:.1f}%)")
    print(f"Average Tokens / Doc: {stats['average_tokens_per_document']}")
    print(f"Binary Dataset Size : {total_bin_mb:,} MB")
    print(f"Encoding Time       : {stats['encoding_time_seconds']} sec")
    print(f"Documents / Second  : {stats['docs_per_second']:,}")
    print(f"Tokens / Second     : {stats['tokens_per_second']:,}")
    print(f"Peak Memory Usage   : {peak_mem_mb} MB")
    print(f"Output Directory    : {stats['output_dir']}")
    print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Production-Quality Streaming Corpus Encoder Engine"
    )
    parser.add_argument(
        "--corpus",
        "-c",
        type=str,
        default=None,
        help="Path to raw text corpus file (default: output/datasets/txt/train.txt or output/corpus/corpus.jsonl)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/tokenizer",
        help="Directory path to trained tokenizer model",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data",
        help="Output directory path for binary dataset files (data/train.bin, data/validation.bin)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.95,
        help="Fraction of documents assigned to training split (default: 0.95)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic dataset splitting (default: 42)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display progress logs during corpus encoding",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print detailed Corpus Encoder Report upon completion",
    )

    args = parser.parse_args(args_list)

    corpus_path = args.corpus
    if not corpus_path:
        default_txt = os.path.join("output", "datasets", "txt", "train.txt")
        default_jsonl = os.path.join("output", "corpus", "corpus.jsonl")
        if os.path.exists(default_txt):
            corpus_path = default_txt
        elif os.path.exists(default_jsonl):
            corpus_path = default_jsonl
        else:
            print("Error: No corpus file provided and default paths ('output/datasets/txt/train.txt', 'output/corpus/corpus.jsonl') do not exist.", file=sys.stderr)
            return 1

    try:
        validate_inputs(corpus_path, args.tokenizer, args.output, args.train_split)
    except CorpusEncoderError as e:
        print(f"Validation Error: {e}", file=sys.stderr)
        return 1

    print("=================================================================")
    print("       Production Streaming Corpus Encoder Engine (Python 3.12)  ")
    print("=================================================================")
    print(f"Corpus Input Path  : {corpus_path}")
    print(f"Tokenizer Path     : {args.tokenizer}")
    print(f"Dataset Output Path: {args.output}")
    print(f"Train/Val Split    : {args.train_split * 100:.1f}% / {(1.0 - args.train_split) * 100:.1f}%")
    print(f"Random Seed        : {args.seed}")
    print("-----------------------------------------------------------------")

    # Load Tokenizer
    if args.verbose:
        print(f"\n[1/4] Loading Tokenizer from '{args.tokenizer}'...")
        sys.stdout.flush()

    tokenizer = Tokenizer.load(args.tokenizer)
    
    if args.verbose:
        print(f"✓ Tokenizer loaded! Vocab Size: {len(tokenizer.vocab):,} tokens.")
        print("\n[2/4] Reading Corpus & Streaming Encoded Tokens...")
        sys.stdout.flush()

    # Create Configuration & Encoder
    config = EncoderConfig(
        corpus_path=corpus_path,
        tokenizer_path=args.tokenizer,
        output_dir=args.output,
        train_split=args.train_split,
        seed=args.seed,
    )
    encoder = CorpusEncoder(config=config, tokenizer=tokenizer)

    def progress_callback(metrics: Dict[str, Any]) -> None:
        if args.verbose:
            mem = get_peak_memory_mb()
            print(
                f"  └─ [Streaming Encoder] {metrics['total_documents']:,} docs processed "
                f"| {metrics['total_tokens']:,} tokens ({metrics['tokens_per_sec']:,} tok/s) "
                f"| RAM: {mem} MB"
            )
            sys.stdout.flush()

    # Execute Encoding Pipeline
    stats = encoder.encode(progress_callback=progress_callback)

    if args.verbose:
        print(f"[3/4] Flushed binary streams: train.bin ({stats['train_tokens']:,} tokens), validation.bin ({stats['val_tokens']:,} tokens).")
        print("\n[4/4] Computing SHA-256 Checksums & Generating metadata.json...")
        sys.stdout.flush()

    # Generate Metadata
    metadata_gen = MetadataGenerator()
    metadata = metadata_gen.generate_and_save(args.output, stats)

    peak_mem = get_peak_memory_mb()

    print("\n✓ Corpus Encoding Complete!")
    print(f"Generated Dataset Artifacts in '{args.output}':")
    print(f"  - {os.path.join(args.output, 'train.bin')}")
    print(f"  - {os.path.join(args.output, 'validation.bin')}")
    print(f"  - {os.path.join(args.output, 'metadata.json')}")

    if args.stats or args.verbose:
        print_report(stats, metadata, peak_mem)

    return 0


if __name__ == "__main__":
    sys.exit(main())
