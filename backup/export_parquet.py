#!/usr/bin/env python3
"""
High-Performance Sharded Parquet Exporter & Hugging Face Publisher.

Features:
- Converts massive JSONL training corpora into compressed, sharded Parquet files (ZSTD compression).
- Reduces dataset disk & upload footprint by ~70-80% compared to raw JSON.
- Native Hugging Face Datasets streaming support (datasets.load_dataset("repo_id", streaming=True)).
- Single-commit instant upload to Hugging Face (no multi-commit churn).

Usage:
  python3 backup/export_parquet.py
  python3 backup/export_parquet.py --input output/corpus/corpus.jsonl --output-dir output/parquet --shard-size 50000
  python3 backup/export_parquet.py --upload --repo enigmare/v2-crawler-parquet --private
"""

import argparse
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, Generator, List, Optional


def load_dotenv():
    """Auto-load .env for HF_TOKEN."""
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


def stream_jsonl_records(input_path: str) -> Generator[Dict[str, Any], None, None]:
    """Stream records from a single JSONL file or directory of JSONL files."""
    if os.path.isfile(input_path):
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
    elif os.path.isdir(input_path):
        for root, _, filenames in os.walk(input_path):
            for fname in filenames:
                if fname.endswith(".jsonl"):
                    full_path = os.path.join(root, fname)
                    with open(full_path, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    yield json.loads(line)
                                except Exception:
                                    continue


def export_to_sharded_parquet(
    input_path: str,
    output_dir: str = "output/parquet",
    shard_size: int = 50000,
    compression: str = "zstd",
) -> List[str]:
    """
    Reads JSONL records in batches and writes compressed Parquet shards.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        print("[Parquet Export Error] 'pyarrow' is required for Parquet export.")
        print("Please install it with: pip install pyarrow")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("📦 HIGH-PERFORMANCE SHARDED PARQUET EXPORTER")
    print("=" * 70)
    print(f"Input Source   : '{input_path}'")
    print(f"Output Directory: '{output_dir}'")
    print(f"Shard Size     : {shard_size:,} documents per file")
    print(f"Compression    : {compression.upper()}")
    print("=" * 70)

    # Standardized PyArrow Schema
    schema = pa.schema([
        ("id", pa.string()),
        ("source", pa.string()),
        ("title", pa.string()),
        ("language", pa.string()),
        ("text", pa.string()),
        ("tokens", pa.int64()),
        ("metadata", pa.string()),
    ])

    current_shard_index = 1
    current_batch: List[Dict[str, Any]] = []
    total_docs = 0
    total_tokens = 0
    parquet_files: List[str] = []
    start_time = time.time()

    def flush_shard(records: List[Dict[str, Any]], shard_idx: int) -> str:
        shard_filename = f"train-{shard_idx:05d}.parquet"
        shard_path = os.path.join(output_dir, shard_filename)

        ids = [r.get("id", f"doc-{idx}") for idx, r in enumerate(records)]
        sources = [r.get("source", "unknown") for r in records]
        titles = [r.get("title", "") for r in records]
        languages = [r.get("language") or (r.get("metadata") or {}).get("language", "Unknown") if isinstance(r.get("metadata"), dict) else "Unknown" for r in records]
        texts = [r.get("text", "") or r.get("content", "") for r in records]
        tokens = [r.get("tokens") or (r.get("metadata") or {}).get("estimatedTokens") or (r.get("metadata") or {}).get("tokens") or max(1, len(r.get("text", "")) // 4) if isinstance(r.get("metadata"), dict) else max(1, len(r.get("text", "")) // 4) for r in records]
        
        metas = []
        for r in records:
            m = r.get("metadata", {})
            metas.append(json.dumps(m) if isinstance(m, dict) else str(m))

        table = pa.Table.from_arrays(
            [
                pa.array(ids, type=pa.string()),
                pa.array(sources, type=pa.string()),
                pa.array(titles, type=pa.string()),
                pa.array(languages, type=pa.string()),
                pa.array(texts, type=pa.string()),
                pa.array(tokens, type=pa.int64()),
                pa.array(metas, type=pa.string()),
            ],
            schema=schema,
        )

        pq.write_table(table, shard_path, compression=compression)
        size_mb = os.path.getsize(shard_path) / (1024 * 1024)
        print(f"  ✅ [Shard {shard_idx:05d}] Wrote {len(records):,} documents ({size_mb:.2f} MB) -> '{shard_filename}'")
        return shard_path

    print("\n[Streaming] Reading training documents and assembling Parquet shards...")
    for record in stream_jsonl_records(input_path):
        current_batch.append(record)
        total_docs += 1
        text_len = len(record.get("text", ""))
        total_tokens += max(1, text_len // 4)

        if len(current_batch) >= shard_size:
            shard_path = flush_shard(current_batch, current_shard_index)
            parquet_files.append(shard_path)
            current_shard_index += 1
            current_batch = []

    # Flush remaining records
    if current_batch:
        shard_path = flush_shard(current_batch, current_shard_index)
        parquet_files.append(shard_path)

    duration = time.time() - start_time
    total_parquet_size = sum(os.path.getsize(p) for p in parquet_files) / (1024 * 1024)

    # Write Dataset Card / README.md for Hugging Face Viewer
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"""---
configs:
- config_name: default
  data_files:
  - split: train
    path: "*.parquet"
dataset_info:
  features:
  - name: id
    dtype: string
  - name: source
    dtype: string
  - name: title
    dtype: string
  - name: language
    dtype: string
  - name: text
    dtype: string
  - name: tokens
    dtype: int64
  - name: metadata
    dtype: string
  splits:
  - name: train
    num_bytes: {int(total_parquet_size * 1024 * 1024)}
    num_examples: {total_docs}
---

# 🚀 5B Pretraining Coding & Reasoning Dataset (Parquet Release)

- **Total Documents:** {total_docs:,}
- **Total Estimated Tokens:** ~{total_tokens:,} tokens
- **Total Shards:** {len(parquet_files)} files ({total_parquet_size:.2f} MB)
- **Format:** High-Performance Compressed Apache Parquet (ZSTD)
- **Exported At:** {datetime.datetime.now(datetime.timezone.utc).isoformat()}
""")

    print("\n" + "=" * 70)
    print("🎉 PARQUET EXPORT COMPLETE")
    print("=" * 70)
    print(f"Total Documents : {total_docs:,}")
    print(f"Total Tokens    : ~{total_tokens / 1_000_000:.2f} Million tokens")
    print(f"Total Shards    : {len(parquet_files)} files")
    print(f"Total Size      : {total_parquet_size:.2f} MB")
    print(f"Export Duration : {duration:.2f}s ({(total_docs / max(1, duration)):.0f} docs/sec)")
    print(f"Output Location : '{output_dir}'")
    print("=" * 70)

    return parquet_files


def upload_parquet_to_hf(
    parquet_dir: str,
    repo_id: str,
    private: bool = True,
    token: Optional[str] = None,
) -> bool:
    """Uploads the entire parquet directory to Hugging Face in a single fast commit."""
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print("[Upload Error] 'huggingface_hub' is required. Install with: pip install huggingface_hub")
        return False

    load_dotenv()
    hf_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    api = HfApi(token=hf_token)

    try:
        create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=hf_token)
        print(f"\n[Hugging Face] Verified Dataset repository: '{repo_id}'")
    except Exception as e:
        print(f"[Hugging Face Notice] {e}")

    print(f"[Hugging Face] Launching single-commit fast upload of '{parquet_dir}' to '{repo_id}'...")
    try:
        api.upload_folder(
            folder_path=parquet_dir,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Add compressed sharded Parquet dataset release",
        )
        print(f"\n✅ [Success] Parquet dataset successfully uploaded to: https://huggingface.co/datasets/{repo_id}")
        return True
    except Exception as e:
        print(f"❌ [Upload Error] Failed to upload Parquet dataset: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Export Training Corpus to High-Performance Sharded Parquet")
    parser.add_argument("--input", "-i", type=str, default=None, help="Input JSONL file or directory (default checks corpus.jsonl, deduplicated.jsonl, transformed/github)")
    parser.add_argument("--output-dir", "-o", type=str, default="output/parquet", help="Output directory for Parquet shards")
    parser.add_argument("--shard-size", "-s", type=int, default=50000, help="Number of documents per Parquet shard")
    parser.add_argument("--compression", "-c", type=str, default="zstd", choices=["zstd", "snappy", "gzip", "none"], help="Parquet compression algorithm")
    parser.add_argument("--upload", action="store_true", help="Upload generated Parquet shards to Hugging Face")
    parser.add_argument("--repo", "-r", type=str, default=None, help="Hugging Face Dataset repo ID (e.g. username/v2-crawler-parquet)")
    parser.add_argument("--private", action="store_true", default=False, help="Set Hugging Face repo as private")
    parser.add_argument("--public", action="store_true", default=False, help="Set Hugging Face repo as public")
    parser.add_argument("--include-paths", nargs="+", default=None, help="Additional files or directories to copy into the upload bundle (e.g. config output/final/corpus_manifest.json)")

    args = parser.parse_args()

    # Automatically resolve best input candidate if not provided
    input_path = args.input
    if not input_path:
        candidates = [
            "output/final/train.jsonl",
            "output/final",
            "output/corpus/corpus.jsonl",
            "output/deduplicated/deduplicated.jsonl",
            "output/transformed",
        ]
        for c in candidates:
            if os.path.exists(c):
                input_path = c
                break

    if not input_path or not os.path.exists(input_path):
        print(f"❌ Error: No valid input dataset found at '{input_path}'.")
        sys.exit(1)

    # 1. Export to Parquet
    parquet_files = export_to_sharded_parquet(
        input_path=input_path,
        output_dir=args.output_dir,
        shard_size=args.shard_size,
        compression=args.compression,
    )

    # 2. Copy manifests & additional files into output directory
    auto_manifests = [
        "output/final/corpus_manifest.json",
        "output/split/split_manifest.json",
        "output/selected/selection_report.json",
        "output/deduplicated/duplicates_removed.json",
    ]
    for m in auto_manifests:
        if os.path.exists(m):
            dest = os.path.join(args.output_dir, os.path.basename(m))
            try:
                import shutil
                shutil.copy2(m, dest)
                print(f"[Bundle] Copied manifest '{m}' -> '{dest}'")
            except Exception:
                pass

    if args.include_paths:
        import shutil
        for inc_path in args.include_paths:
            if os.path.exists(inc_path):
                dest_name = os.path.basename(inc_path.rstrip("/\\"))
                dest = os.path.join(args.output_dir, dest_name)
                try:
                    if os.path.isdir(inc_path):
                        shutil.copytree(inc_path, dest, dirs_exist_ok=True)
                    else:
                        shutil.copy2(inc_path, dest)
                    print(f"[Bundle] Copied additional path '{inc_path}' -> '{dest}'")
                except Exception as e:
                    print(f"[Bundle Warning] Failed to copy '{inc_path}': {e}")

    # 3. Upload if requested
    if args.upload:
        if not args.repo:
            print("\n❌ Error: --repo is required when --upload is specified (e.g. --repo username/v2-crawler-parquet)")
            sys.exit(1)

        is_private = not args.public
        upload_parquet_to_hf(
            parquet_dir=args.output_dir,
            repo_id=args.repo,
            private=is_private,
        )


if __name__ == "__main__":
    main()
