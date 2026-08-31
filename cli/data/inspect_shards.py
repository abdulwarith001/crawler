#!/usr/bin/env python3
"""
CLI tool for inspecting binary shards, decoding token sequences, and viewing corpus manifests.

Usage:
    PYTHONPATH=. python3 cli/data/inspect_shards.py --manifest data/shards/corpus_manifest.json
    PYTHONPATH=. python3 cli/data/inspect_shards.py --shard-file data/shards/code/shard_00000.bin --num-tokens 50
"""

import argparse
import json
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.tokenizer import Tokenizer


def inspect_manifest(manifest_path: str):
    if not os.path.exists(manifest_path):
        print(f"❌ Manifest not found at '{manifest_path}'")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 75)
    print("                📊 CORPUS MANIFEST REPORT")
    print("=" * 75)
    print(f"  Corpus Version    : {data.get('corpus_version')}")
    print(f"  Created At        : {data.get('created_at')}")
    print(f"  Tokenizer         : {data.get('tokenizer', {}).get('path')} (Vocab: {data.get('tokenizer', {}).get('vocab_size')})")
    print(f"  Total Tokens      : {data.get('summary', {}).get('total_tokens', 0):,}")
    print(f"  Total Shards      : {data.get('summary', {}).get('total_shards', 0):,}")
    print(f"  Documents Ingested: {data.get('summary', {}).get('total_documents_ingested', 0):,}")
    print(f"  Documents Kept    : {data.get('summary', {}).get('total_documents_kept', 0):,}")
    print(f"  Exact Dups Removed: {data.get('summary', {}).get('exact_duplicates_removed', 0):,}")
    print(f"  Near Dups Removed : {data.get('summary', {}).get('near_duplicates_removed', 0):,}")
    print(f"  Contaminated Docs : {data.get('summary', {}).get('contaminated_documents_removed', 0):,}")
    print("=" * 75)
    print("  DOMAIN BREAKDOWN:")
    for d_name, d_info in data.get("domains", {}).items():
        print(f"  • {d_name.upper():<16}: {d_info.get('total_tokens', 0):>12,} tokens ({d_info.get('percentage', 0):>5.1f}%) | {d_info.get('num_shards', 0):>4} shards")
    print("=" * 75)


def inspect_shard_file(shard_path: str, num_tokens: int = 100, tokenizer_path: str = "models/v2/tokenizer"):
    if not os.path.exists(shard_path):
        print(f"❌ Shard file not found at '{shard_path}'")
        return

    # Check file size & load uint16 memmap
    file_size = os.path.getsize(shard_path)
    total_tokens = file_size // 2
    tokens = np.fromfile(shard_path, dtype=np.uint16, count=num_tokens)

    print("=" * 75)
    print(f"  📦 SHARD FILE: {os.path.basename(shard_path)}")
    print("=" * 75)
    print(f"  Path              : {shard_path}")
    print(f"  Size              : {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
    print(f"  Total Tokens      : {total_tokens:,}")
    print(f"  Sample Tokens     : {tokens[:20].tolist()} ...")
    print("=" * 75)

    # Attempt decode
    try:
        tokenizer = Tokenizer.from_directory(tokenizer_path)
        decoded = tokenizer.decode(tokens.tolist())
        print("  📝 DECODED TEXT PREVIEW:")
        print("-" * 75)
        print(decoded[:500])
        print("-" * 75)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Corpus Manifest and Shard Inspector")
    parser.add_argument("--manifest", type=str, default=None, help="Path to corpus_manifest.json")
    parser.add_argument("--shard-file", type=str, default=None, help="Path to a single .bin shard file")
    parser.add_argument("--num-tokens", type=int, default=100, help="Number of sample tokens to inspect")
    parser.add_argument("--tokenizer", type=str, default="models/v2/tokenizer", help="Tokenizer path")

    args = parser.parse_args()

    if args.manifest:
        inspect_manifest(args.manifest)
    elif args.shard_file:
        inspect_shard_file(args.shard_file, num_tokens=args.num_tokens, tokenizer_path=args.tokenizer)
    else:
        # Default look for corpus_manifest.json
        if os.path.exists("data/shards/corpus_manifest.json"):
            inspect_manifest("data/shards/corpus_manifest.json")
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
