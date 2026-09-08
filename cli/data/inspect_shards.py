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


def inspect_manifest(manifest_path: str, tokenizer_path: str = "models/v3/tokenizer", num_samples: int = 150, random_sample: bool = False):
    if not os.path.exists(manifest_path):
        print(f"❌ Manifest not found at '{manifest_path}'")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print("                📊 CORPUS MANIFEST REPORT")
    print("=" * 80)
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
    print("=" * 80)
    print("  DOMAIN BREAKDOWN:")
    for d_name, d_info in data.get("domains", {}).items():
        print(f"  • {d_name.upper():<16}: {d_info.get('total_tokens', 0):>12,} tokens ({d_info.get('percentage', 0):>5.1f}%) | {d_info.get('num_shards', 0):>4} shards")
    print("=" * 80)

    # Load Tokenizer to decode live sample text from shards
    tok = None
    if os.path.exists(os.path.join(tokenizer_path, "tokenizer.json")):
        try:
            from tokenizers import Tokenizer as HFTokenizer
            tok = HFTokenizer.from_file(os.path.join(tokenizer_path, "tokenizer.json"))
        except Exception:
            pass

    if tok:
        print("\n" + "=" * 80)
        mode_str = " (RANDOM SHARD & OFFSET MODE)" if random_sample else ""
        print(f"  🔍 LIVE DECODED TEXT PREVIEW ACROSS ACTIVE DOMAIN SHARDS{mode_str}")
        print("=" * 80)
        manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
        
        for d_name in data.get("domains", {}).keys():
            import glob
            import random
            candidates = sorted(glob.glob(os.path.join(manifest_dir, d_name, "train", "shard_*.bin")))
            if not candidates:
                candidates = sorted(glob.glob(os.path.join(manifest_dir, d_name, "**", "shard_*.bin"), recursive=True))
            
            if candidates:
                shard_candidate = random.choice(candidates) if random_sample else candidates[0]
                dtype_name = data.get("tokenizer", {}).get("dtype", "uint16")
                np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32
                dtype_size = 2 if dtype_name == "uint16" else 4

                file_size = os.path.getsize(shard_candidate)
                total_file_tokens = file_size // dtype_size
                token_offset = 0
                if random_sample and total_file_tokens > num_samples:
                    token_offset = random.randint(0, total_file_tokens - num_samples)

                arr = np.fromfile(shard_candidate, dtype=np_dtype, count=num_samples, offset=token_offset * dtype_size)
                decoded_text = tok.decode(arr.tolist()).strip()
                # Clean up display text
                clean_text = decoded_text.replace("Ġ", " ").replace("Ċ", "\n")
                offset_str = f" @ token offset {token_offset:,}" if token_offset > 0 else ""
                print(f"\n🏷️  DOMAIN: [{d_name.upper()}] (From {os.path.relpath(shard_candidate, manifest_dir)}{offset_str})")
                print("-" * 80)
                preview = clean_text[:400] + ("..." if len(clean_text) > 400 else "")
                print(preview)
                print("-" * 80)
        print("=" * 80)


def inspect_shard_file(shard_path: str, num_tokens: int = 150, tokenizer_path: str = "models/v3/tokenizer", dtype: str = "uint16", random_sample: bool = False):
    if not os.path.exists(shard_path):
        print(f"❌ Shard file not found at '{shard_path}'")
        return

    import random
    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    dtype_size = 2 if dtype == "uint16" else 4

    # Check file size & load memmap
    file_size = os.path.getsize(shard_path)
    total_tokens = file_size // dtype_size
    token_offset = 0
    if random_sample and total_tokens > num_tokens:
        token_offset = random.randint(0, total_tokens - num_tokens)

    tokens = np.fromfile(shard_path, dtype=np_dtype, count=num_tokens, offset=token_offset * dtype_size)

    offset_str = f" (Sampled at token offset {token_offset:,})" if token_offset > 0 else ""
    print("=" * 80)
    print(f"  📦 SHARD FILE: {os.path.basename(shard_path)}{offset_str}")
    print("=" * 80)
    print(f"  Path              : {shard_path}")
    print(f"  Data Type         : {dtype} ({dtype_size} bytes/token)")
    print(f"  Size              : {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
    print(f"  Total Tokens      : {total_tokens:,}")
    print(f"  Sample Tokens     : {tokens[:15].tolist()} ...")
    print("=" * 80)

    # Attempt decode
    try:
        from tokenizers import Tokenizer as HFTokenizer
        tok_file = os.path.join(tokenizer_path, "tokenizer.json") if os.path.isdir(tokenizer_path) else tokenizer_path
        tok = HFTokenizer.from_file(tok_file)
        decoded = tok.decode(tokens.tolist()).strip().replace("Ġ", " ").replace("Ċ", "\n")
        print("  📝 DECODED TEXT PREVIEW:")
        print("-" * 80)
        print(decoded)
        print("-" * 80)
    except Exception as e:
        print(f"  ⚠️ Tokenizer decode failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Corpus Manifest and Shard Inspector")
    parser.add_argument("--manifest", type=str, default=None, help="Path to corpus_manifest.json")
    parser.add_argument("--shard-file", type=str, default=None, help="Path to a single .bin shard file")
    parser.add_argument("--num-tokens", type=int, default=150, help="Number of sample tokens to inspect")
    parser.add_argument("--dtype", type=str, default="uint16", choices=["uint16", "uint32"], help="Token integer datatype (default: uint16)")
    parser.add_argument("--tokenizer", type=str, default="models/v3/tokenizer", help="Tokenizer path")
    parser.add_argument("--random", action="store_true", help="Randomly select shards and offsets for diverse inspection")

    args = parser.parse_args()

    if args.manifest:
        inspect_manifest(args.manifest, tokenizer_path=args.tokenizer, num_samples=args.num_tokens, random_sample=args.random)
    elif args.shard_file:
        inspect_shard_file(args.shard_file, num_tokens=args.num_tokens, tokenizer_path=args.tokenizer, dtype=args.dtype, random_sample=args.random)
    else:
        if os.path.exists("data/shards/corpus_manifest.json"):
            inspect_manifest("data/shards/corpus_manifest.json", tokenizer_path=args.tokenizer, num_samples=args.num_tokens, random_sample=args.random)
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
