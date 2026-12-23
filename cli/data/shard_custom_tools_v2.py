#!/usr/bin/env python3
"""
Standalone Stage 2 Tool-Calling Sharder (Zero-Overwrite, Byte-Identical Format).

Compiles newly generated custom tool trajectories (output/custom_tools/<domain>.jsonl)
into uint16 binary shards using the exact Stage 2 pipeline (LocalCorpusIngestor +
ParallelShardingEngine + models/v3/tokenizer), split into train/ (98%), val/ (1%),
and test/ (1%), with non-colliding shard indices starting at --start-index (default: 1)
so files upload cleanly into enigmare/v3-crawler/data/shards/stage2/tool_calling/
without overwriting existing shard_wXX_00000.bin files.

Usage:
    PYTHONPATH=. .venv/bin/python cli/data/shard_custom_tools_v2.py \
        --input output/custom_tools \
        --output-dir data/shards/stage2_new_tools \
        --start-index 1
"""

import argparse
import glob
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.data_pipeline.ingestor import LocalCorpusIngestor
from llm.data_pipeline.parallel_engine import ParallelShardingEngine


SHARD_NAME_RE = re.compile(r"^shard_w(\d+)_(\d+)\.bin$")


def shift_shard_indices(tool_calling_dir: str, start_index: int = 1) -> int:
    """
    Shift shard_wXX_00000.bin -> shard_wXX_{start_index:05d}.bin across train/val/test
    so newly compiled shards never collide with existing 00000 shards on Hugging Face.
    """
    if start_index <= 0:
        return 0

    renamed = 0
    for split in ("train", "val", "test"):
        split_dir = os.path.join(tool_calling_dir, split)
        if not os.path.isdir(split_dir):
            continue
        files = sorted(glob.glob(os.path.join(split_dir, "shard_w*.bin")), reverse=True)
        for path in files:
            base = os.path.basename(path)
            m = SHARD_NAME_RE.match(base)
            if not m:
                continue
            worker_id = int(m.group(1))
            old_idx = int(m.group(2))
            new_idx = old_idx + start_index
            new_name = f"shard_w{worker_id:02d}_{new_idx:05d}.bin"
            new_path = os.path.join(split_dir, new_name)
            os.rename(path, new_path)
            renamed += 1
    return renamed


def _stream_domain_dir_or_file(input_path: str):
    """Stream raw documents round-robin across all top-level domain *.jsonl files (excluding quarantine) or a single file."""
    if os.path.isdir(input_path):
        domain_paths = sorted(
            p for p in glob.glob(os.path.join(input_path, "*.jsonl"))
            if not os.path.basename(p).startswith("quarantine")
        )
        ingestors = [LocalCorpusIngestor(input_path=p).stream_documents() for p in domain_paths]
        active = list(ingestors)
        while active:
            next_active = []
            for it in active:
                try:
                    yield next(it)
                    next_active.append(it)
                except StopIteration:
                    continue
            active = next_active
    else:
        yield from LocalCorpusIngestor(input_path=input_path).stream_documents()


def shard_custom_tools(
    input_path: str,
    output_dir: str = "data/shards/stage2_new_tools",
    tokenizer_path: str = "models/v3/tokenizer",
    tokens_per_shard: int = 50_000_000,
    num_workers: int = 8,
    start_index: int = 1,
    train_ratio: float = 0.98,
    val_ratio: float = 0.01,
) -> dict:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input JSONL or domain folder not found: '{input_path}'")

    os.makedirs(output_dir, exist_ok=True)
    engine = ParallelShardingEngine(
        tokenizer_path=tokenizer_path,
        output_base_dir=output_dir,
        tokens_per_shard=tokens_per_shard,
        dtype="uint16",
        split_config={"train": train_ratio, "val": val_ratio, "test": max(0.0, 1.0 - train_ratio - val_ratio)},
        enable_dedup=True,
        enable_decontam=False,
        num_workers=num_workers,
    )

    result = engine.run_pipeline(
        sources={"custom_tools": ("tool_calling", _stream_domain_dir_or_file(input_path))},
        domain_targets=None,
    )

    tool_dir = os.path.join(output_dir, "tool_calling")
    renamed = shift_shard_indices(tool_dir, start_index=start_index)
    result["renamed_shards"] = renamed
    result["tool_calling_dir"] = tool_dir
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile Stage 2 custom_tools JSONL into indistinguishable .bin shards")
    parser.add_argument("--input", type=str, default="output/custom_tools", help="Input domain folder or JSONL file")
    parser.add_argument("--output-dir", type=str, default="data/shards/stage2_new_tools", help="Base output directory")
    parser.add_argument("--tokenizer", type=str, default="models/v3/tokenizer", help="Tokenizer directory")
    parser.add_argument("--tokens-per-shard", type=int, default=50_000_000, help="Tokens per train shard (default: 50M)")
    parser.add_argument("--num-workers", type=int, default=8, help="Parallel sharding workers (default: 8)")
    parser.add_argument("--start-index", type=int, default=1, help="Starting shard index offset (default: 1 to avoid overwriting 00000)")
    args = parser.parse_args()

    res = shard_custom_tools(
        input_path=args.input,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        tokens_per_shard=args.tokens_per_shard,
        num_workers=args.num_workers,
        start_index=args.start_index,
    )
    print("\n" + "=" * 80)
    print("  ✅ STAGE 2 NEW TOOL SHARDS READY FOR HUGGING FACE UPLOAD")
    print("=" * 80)
    print(f"  Output Folder   : {res['tool_calling_dir']}")
    print(f"  Tokens Written  : {res['total_tokens_written']:,}")
    print(f"  Shards Shifted  : {res['renamed_shards']} (starting at index {args.start_index:05d})")
    print("  Upload Command  :")
    print(f"    huggingface-cli upload enigmare/v3-crawler {res['tool_calling_dir']} data/shards/stage2/tool_calling --repo-type dataset")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
