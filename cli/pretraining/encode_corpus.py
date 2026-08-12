#!/usr/bin/env python3
"""
CLI entrypoint for Corpus Encoding Pipeline.

Converts raw text or split dataset files into binary token datasets:
- data/train.bin
- data/validation.bin
- data/test.bin (if test set available)
- data/metadata.json

Usage examples:
    # 1. Automatic pre-split dataset encoding (reads output/datasets/txt/):
    python encode_corpus.py --tokenizer models/tokenizer --output data --stats

    # 2. Single corpus file with random train/val split:
    python encode_corpus.py --corpus output/corpus/corpus.jsonl --tokenizer models/tokenizer --output data --train-split 0.95 --stats
"""

import argparse
import json
import os
import resource
import sys
import time
from typing import Any, Dict, List, Tuple

from llm.encoder.binary_serializer import BinarySerializer
from llm.encoder.config import EncoderConfig
from llm.encoder.corpus_encoder import CorpusEncoder
from llm.encoder.corpus_reader import CorpusReader
from llm.encoder.document_encoder import DocumentEncoder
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


def validate_inputs(tokenizer_path: str, output_dir: str) -> None:
    """
    Validate input parameters before launching pipeline.
    """
    if not os.path.exists(tokenizer_path):
        raise TokenizerNotFoundError(f"Tokenizer directory does not exist: '{tokenizer_path}'")

    tokenizer_file = os.path.join(tokenizer_path, "tokenizer.json")
    vocab_file = os.path.join(tokenizer_path, "vocab.json")
    if not os.path.exists(tokenizer_file) and not os.path.exists(vocab_file):
        raise TokenizerNotFoundError(f"Missing required tokenizer artifacts in '{tokenizer_path}'")

    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        raise InvalidOutputDirectoryError(f"Cannot create or write to output directory '{output_dir}': {e}")


def encode_single_split_file(
    file_path: str,
    output_bin_path: str,
    tokenizer: Tokenizer,
    buffer_size: int = 1_000_000,
    verbose: bool = False,
    split_name: str = "train",
) -> Tuple[int, int, int]:
    """
    Directly encode a single text or JSONL file into a binary .bin file.
    
    Returns (doc_count, token_count, bytes_written).
    """
    reader = CorpusReader(file_path)
    doc_encoder = DocumentEncoder(tokenizer, append_eos=True)
    vocab_size = len(tokenizer.vocab)

    serializer = BinarySerializer(
        file_path=output_bin_path,
        vocab_size=vocab_size,
        buffer_size=buffer_size,
    )

    doc_count = 0
    token_count = 0
    start_time = time.time()

    with serializer:
        for doc in reader:
            doc_count += 1
            tokens = doc_encoder.encode_document(doc)
            if tokens:
                serializer.write_tokens(tokens)
                token_count += len(tokens)

            if verbose and doc_count % 10000 == 0:
                elapsed = max(0.001, time.time() - start_time)
                mem = get_peak_memory_mb()
                print(
                    f"  └─ [{split_name.upper()}] {doc_count:,} docs | {token_count:,} tokens "
                    f"({round(token_count/elapsed):,} tok/s) | RAM: {mem} MB"
                )
                sys.stdout.flush()

    return doc_count, token_count, serializer.total_bytes_written


def print_report(stats: Dict[str, Any], metadata: Dict[str, Any], peak_mem_mb: float) -> None:
    """
    Print Corpus Encoder Report.
    """
    print("\n==================================================")
    print("              CORPUS ENCODER REPORT               ")
    print("==================================================")
    print(f"Total Documents     : {stats['total_documents']:,}")
    print(f"Vocabulary Size     : {stats['vocab_size']:,}")
    print(f"Datatype (dtype)    : {stats['dtype']}")
    print(f"Total Tokens        : {stats['total_tokens']:,}")
    print(f"Train Tokens        : {stats['train_tokens']:,}")
    print(f"Validation Tokens   : {stats['val_tokens']:,}")
    if stats.get("test_tokens", 0) > 0:
        print(f"Test Tokens         : {stats['test_tokens']:,}")
    print(f"Average Tokens / Doc: {stats['average_tokens_per_document']}")
    print(f"Encoding Time       : {stats['encoding_time_seconds']} sec")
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
        help="Path to raw text corpus file (e.g. output/datasets/txt/train.txt or output/corpus/corpus.jsonl)",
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
        help="Output directory path for binary dataset files (data/train.bin, data/validation.bin, data/test.bin)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.95,
        help="Fraction of documents assigned to training split if using single un-split corpus (default: 0.95)",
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

    try:
        validate_inputs(args.tokenizer, args.output)
    except CorpusEncoderError as e:
        print(f"Validation Error: {e}", file=sys.stderr)
        return 1

    # Check for pre-split dataset files from JS Dataset Splitter
    txt_dir = os.path.join("output", "datasets", "txt")
    jsonl_dir = os.path.join("output", "datasets", "jsonl")

    train_file = None
    val_file = None
    test_file = None

    if args.corpus:
        if not os.path.exists(args.corpus):
            print(f"Error: Specified corpus path '{args.corpus}' does not exist.", file=sys.stderr)
            return 1

        if os.path.isdir(args.corpus):
            txt_train = os.path.join(args.corpus, "train.txt")
            jsonl_train = os.path.join(args.corpus, "train.jsonl")

            if os.path.exists(txt_train):
                train_file = txt_train
                val_cand = os.path.join(args.corpus, "validation.txt")
                test_cand = os.path.join(args.corpus, "test.txt")
                if os.path.exists(val_cand):
                    val_file = val_cand
                if os.path.exists(test_cand):
                    test_file = test_cand
            elif os.path.exists(jsonl_train):
                train_file = jsonl_train
                val_cand = os.path.join(args.corpus, "validation.jsonl")
                test_cand = os.path.join(args.corpus, "test.jsonl")
                if os.path.exists(val_cand):
                    val_file = val_cand
                if os.path.exists(test_cand):
                    test_file = test_cand
            else:
                files = [f for f in os.listdir(args.corpus) if f.endswith(".txt") or f.endswith(".jsonl")]
                if files:
                    train_file = os.path.join(args.corpus, sorted(files)[0])
                else:
                    print(f"Error: No .txt or .jsonl corpus files found in directory '{args.corpus}'.", file=sys.stderr)
                    return 1
        else:
            train_file = args.corpus
            parent_dir = os.path.dirname(args.corpus)
            ext = ".txt" if args.corpus.endswith(".txt") else (".jsonl" if args.corpus.endswith(".jsonl") else "")
            if ext:
                v_cand = os.path.join(parent_dir, f"validation{ext}")
                t_cand = os.path.join(parent_dir, f"test{ext}")
                if os.path.exists(v_cand):
                    val_file = v_cand
                if os.path.exists(t_cand):
                    test_file = t_cand
    elif os.path.exists(os.path.join(txt_dir, "train.txt")):
        train_file = os.path.join(txt_dir, "train.txt")
        val_file = os.path.join(txt_dir, "validation.txt") if os.path.exists(os.path.join(txt_dir, "validation.txt")) else None
        test_file = os.path.join(txt_dir, "test.txt") if os.path.exists(os.path.join(txt_dir, "test.txt")) else None
    elif os.path.exists(os.path.join(jsonl_dir, "train.jsonl")):
        train_file = os.path.join(jsonl_dir, "train.jsonl")
        val_file = os.path.join(jsonl_dir, "validation.jsonl") if os.path.exists(os.path.join(jsonl_dir, "validation.jsonl")) else None
        test_file = os.path.join(jsonl_dir, "test.jsonl") if os.path.exists(os.path.join(jsonl_dir, "test.jsonl")) else None
    elif os.path.exists(os.path.join("output", "corpus", "corpus.jsonl")):
        train_file = os.path.join("output", "corpus", "corpus.jsonl")

    if not train_file:
        print("Error: No corpus file found in output/datasets/ or output/corpus/.", file=sys.stderr)
        return 1

    print("=================================================================")
    print("       Production Streaming Corpus Encoder Engine (Python 3.12)  ")
    print("=================================================================")
    print(f"Train Corpus Path  : {train_file}")
    if val_file:
        print(f"Val Corpus Path    : {val_file}")
    if test_file:
        print(f"Test Corpus Path   : {test_file}")
    print(f"Tokenizer Path     : {args.tokenizer}")
    print(f"Dataset Output Path: {args.output}")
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

    start_time = time.time()
    vocab_size = len(tokenizer.vocab)
    dtype_str = "uint16" if vocab_size < 65536 else "uint32"

    if val_file:
        # Pre-split Mode: Encode train, validation, and test directly
        train_bin = os.path.join(args.output, "train.bin")
        val_bin = os.path.join(args.output, "validation.bin")
        test_bin = os.path.join(args.output, "test.bin")

        if args.verbose:
            print(f"Encoding pre-split dataset files...")

        tr_docs, tr_toks, tr_bytes = encode_single_split_file(
            train_file, train_bin, tokenizer, verbose=args.verbose, split_name="train"
        )
        v_docs, v_toks, v_bytes = encode_single_split_file(
            val_file, val_bin, tokenizer, verbose=args.verbose, split_name="val"
        )
        te_docs, te_toks, te_bytes = (0, 0, 0)
        if test_file:
            te_docs, te_toks, te_bytes = encode_single_split_file(
                test_file, test_bin, tokenizer, verbose=args.verbose, split_name="test"
            )

        total_docs = tr_docs + v_docs + te_docs
        total_toks = tr_toks + v_toks + te_toks
        elapsed = max(0.001, round(time.time() - start_time, 4))

        stats = {
            "corpus_path": train_file,
            "tokenizer_path": args.tokenizer,
            "vocab_size": vocab_size,
            "dtype": dtype_str,
            "train_split": round(tr_toks / max(1, total_toks), 4),
            "seed": args.seed,
            "total_documents": total_docs,
            "skipped_documents": 0,
            "total_tokens": total_toks,
            "train_tokens": tr_toks,
            "val_tokens": v_toks,
            "test_tokens": te_toks,
            "train_docs": tr_docs,
            "val_docs": v_docs,
            "test_docs": te_docs,
            "average_tokens_per_document": round(total_toks / max(1, total_docs), 2),
            "encoding_time_seconds": elapsed,
            "docs_per_second": round(total_docs / elapsed, 1),
            "tokens_per_second": round(total_toks / elapsed, 1),
            "train_binary_bytes": tr_bytes,
            "val_binary_bytes": v_bytes,
            "test_binary_bytes": te_bytes,
            "output_dir": args.output,
        }
    else:
        # Single File PRNG Split Mode
        config = EncoderConfig(
            corpus_path=train_file,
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

        stats = encoder.encode(progress_callback=progress_callback)

    if args.verbose:
        print(f"\n[3/4] Flushed binary streams: train.bin ({stats['train_tokens']:,} tokens), validation.bin ({stats['val_tokens']:,} tokens).")
        if stats.get("test_tokens", 0) > 0:
            print(f"      test.bin ({stats['test_tokens']:,} tokens).")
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
    if os.path.exists(os.path.join(args.output, 'test.bin')):
        print(f"  - {os.path.join(args.output, 'test.bin')}")
    print(f"  - {os.path.join(args.output, 'metadata.json')}")

    if args.stats or args.verbose:
        print_report(stats, metadata, peak_mem)

    return 0


if __name__ == "__main__":
    sys.exit(main())
