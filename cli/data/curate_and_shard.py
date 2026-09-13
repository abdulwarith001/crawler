#!/usr/bin/env python3
"""
CLI entrypoint to execute the 8-Stage Data Curation, Deduplication, Decontamination, and Sharding Pipeline.

Usage:
    PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml
    PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml --source african_data
"""

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings

# Suppress harmless Python 3.12 regex syntax warnings triggered by ingested raw code files
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="datasets")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Auto-load .env file if present
def _load_env():
    env_file = os.path.join(REPO_ROOT, ".env")
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k not in os.environ:
                        os.environ[k] = v

_load_env()

from llm.data_pipeline import (
    ConcurrentPrefetchStream,
    CorpusManifestGenerator,
    DataPipelineConfig,
    DataPipelineOrchestrator,
    HuggingFaceStreamIngestor,
    LocalCorpusIngestor,
    ParallelShardingEngine,
)
from llm.tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description="8-Stage Data Curation & Sharding Engine")
    parser.add_argument("--config", type=str, default="config/yaml/stage1/data_pipeline.yaml", help="Path to data_pipeline.yaml")
    parser.add_argument("--source", type=str, default=None, help="Execute specific source only")
    parser.add_argument("--tokens-per-shard", type=int, default=None, help="Override tokens per shard")
    parser.add_argument("--max-shards", type=int, default=None, help="Max number of binary shards to generate per source")
    parser.add_argument("--target-tokens", type=int, default=None, help="Explicit target token ceiling for the domain")
    parser.add_argument("--incremental-tokens", type=int, default=None, help="Stream this exact number of fresh tokens on top of existing shards")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel worker processes (overrides YAML)")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output base dir")

    args = parser.parse_args()

    config_path = args.config
    if not os.path.exists(config_path) and os.path.exists("config/yaml/data_pipeline.yaml"):
        config_path = "config/yaml/data_pipeline.yaml"

    print("=" * 80)
    print("      🚀 PRODUCTION 8-STAGE DATA CURATION & SHARDING ENGINE")
    print("=" * 80)
    print(f"  Configuration File : {config_path}")

    config = DataPipelineConfig.from_yaml(config_path)
    output_base_dir = args.output_dir or config.sharding.output_base_dir
    tokens_per_shard = args.tokens_per_shard or config.sharding.tokens_per_shard
    max_shards = args.max_shards if args.max_shards is not None else config.sharding.max_shards
    num_workers = args.workers or config.sharding.num_workers or min(12, os.cpu_count() or 4)

    print(f"  Output Base Dir    : {output_base_dir}")
    print(f"  Tokens / Shard     : {tokens_per_shard:,}")
    if hasattr(config, "corpus") and hasattr(config.corpus, "target_tokens"):
        print(f"  Target Corpus      : {config.corpus.target_tokens:,} tokens ({config.corpus.target_tokens / 1e12:.2f}T tokens)")
    if hasattr(config, "split") and config.split:
        print(f"  Split Partition    : {config.split.train * 100:.1f}% Train | {config.split.val * 100:.1f}% Val | {config.split.test * 100:.1f}% Test")
    print(f"  Parallel Workers   : {num_workers} Processes (Configured via YAML / CLI)")
    if max_shards is not None:
        print(f"  Max Shards / Source: {max_shards}")
    else:
        print(f"  Max Shards / Source: Unlimited (Streaming until target reached)")
    print(f"  Tokenizer Model    : {config.tokenizer.path} (Vocab: {config.tokenizer.vocab_size:,})")
    print("=" * 80)
    print()

    # Enforce strict tokenizer presence (Hard fail if missing)
    tokenizer_path = config.tokenizer.path
    tok_json = os.path.join(tokenizer_path, "tokenizer.json")
    tok_vocab = os.path.join(tokenizer_path, "vocab.json")

    if not os.path.exists(tokenizer_path) or (not os.path.exists(tok_json) and not os.path.exists(tok_vocab)):
        print(f"\n❌ FATAL ERROR: Required Tokenizer not found at '{tokenizer_path}'!", file=sys.stderr)
        print("   The Data Curation & Binary Sharding Engine requires a trained production tokenizer to encode token IDs.", file=sys.stderr)
        print("   👉 To train the tokenizer:  PYTHONPATH=. python3 cli/pretraining/train_tokenizer.py --config config/yaml/tokenizer.yaml", file=sys.stderr)
        print("   👉 To restore from cloud:   ./bin/restore.sh --stage models\n", file=sys.stderr)
        sys.exit(1)

    sources_to_run = [args.source] if args.source else list(config.sources.keys())
    # Load existing stream state for safe resumption without re-reading processed rows
    state_file = os.path.join(output_base_dir, "sharding_state.json")
    stream_state: Dict[str, Any] = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                stream_state = json.load(f)
            print(f"🔄 Resuming from existing sharding state in '{state_file}'...")
        except Exception:
            stream_state = {}

    prepared_sources: Dict[str, Tuple[str, Any]] = {}
    domain_targets: Dict[str, int] = {}

    for s_name in sources_to_run:
        if s_name not in config.sources:
            print(f"⚠️ Source '{s_name}' not found in configuration.")
            continue

        s_cfg = config.sources[s_name]
        state_entry = stream_state.get(s_name, {})
        skip_docs_count = state_entry.get("docs_consumed", 0)
        if skip_docs_count > 0:
            print(f"  ⏭️ Fast-forwarding '{s_name}' by skipping {skip_docs_count:,} previously sharded documents.")

        # Calculate target tokens
        existing_bins = glob.glob(os.path.join(output_base_dir, s_cfg.domain, "**", "*.bin"), recursive=True)
        dtype_sz = 2 if config.tokenizer.dtype == "uint16" else 4
        existing_tokens = sum(os.path.getsize(b) // dtype_sz for b in existing_bins)

        if args.incremental_tokens:
            domain_targets[s_cfg.domain] = existing_tokens + args.incremental_tokens
        elif args.target_tokens:
            domain_targets[s_cfg.domain] = args.target_tokens
        elif hasattr(config, "corpus") and hasattr(config.corpus, "target_tokens") and config.corpus.target_tokens:
            source_target_tokens = int(config.corpus.target_tokens * s_cfg.mixture_weight)
            if len(sources_to_run) == 1:
                # If running a single source on top of existing shards, make target incremental
                domain_targets[s_cfg.domain] = existing_tokens + source_target_tokens
            else:
                domain_targets[s_cfg.domain] = domain_targets.get(s_cfg.domain, 0) + source_target_tokens

        # 1. Ingest Stream
        if s_cfg.sub_sources:
            streams = []
            per_sub_skip = skip_docs_count // max(1, len(s_cfg.sub_sources))
            for sub in s_cfg.sub_sources:
                if sub.type == "local" and sub.input_path and (os.path.exists(sub.input_path) or glob.glob(sub.input_path)):
                    sub_ingestor = LocalCorpusIngestor(sub.input_path, skip_docs=per_sub_skip)
                    streams.append(sub_ingestor.stream_documents())
                elif sub.dataset_name:
                    sub_ingestor = HuggingFaceStreamIngestor(
                        dataset_name=sub.dataset_name,
                        subset=sub.subset,
                        split=getattr(sub, "split", None) or "train",
                        skip_docs=per_sub_skip,
                        filters=getattr(sub, "filters", {}),
                    )
                    streams.append(sub_ingestor.stream_documents())

            doc_stream = ConcurrentPrefetchStream(
                streams=streams,
                max_docs=getattr(config.prefetch, "max_docs", 25000),
                max_memory_mb=getattr(config.prefetch, "max_memory_mb", 8192),
            )
        elif s_cfg.type == "local" and s_cfg.input_path and (os.path.exists(s_cfg.input_path) or glob.glob(s_cfg.input_path)):
            ingestor = LocalCorpusIngestor(s_cfg.input_path, skip_docs=skip_docs_count)
            doc_stream = ingestor.stream_documents()
        elif s_cfg.fallback_dataset_name:
            ingestor = HuggingFaceStreamIngestor(
                dataset_name=s_cfg.fallback_dataset_name,
                subset=s_cfg.subset,
                skip_docs=skip_docs_count,
                filters=getattr(s_cfg, "filters", {}),
            )
            doc_stream = ingestor.stream_documents()
        elif s_cfg.type in ("hf_stream", "hf_dataset") and s_cfg.dataset_name:
            if s_cfg.languages:
                STACK_DIR_MAP = {
                    "python": "python",
                    "typescript": "typescript",
                    "javascript": "javascript",
                    "rust": "rust",
                    "cpp": "cpp",
                    "c++": "cpp",
                    "go": "go",
                    "java": "java",
                    "sql": "sql",
                    "bash": "shell",
                    "shell": "shell",
                }
                streams = []
                per_lang_skip = skip_docs_count // max(1, len(s_cfg.languages))
                for lang in s_cfg.languages:
                    mapped_lang = STACK_DIR_MAP.get(lang.lower(), lang.lower())
                    ingestor = HuggingFaceStreamIngestor(
                        dataset_name=s_cfg.dataset_name,
                        subset=mapped_lang,
                        skip_docs=per_lang_skip,
                    )
                    streams.append(ingestor.stream_documents())

                doc_stream = ConcurrentPrefetchStream(
                    streams=streams,
                    max_docs=getattr(config.prefetch, "max_docs", 25000),
                    max_memory_mb=getattr(config.prefetch, "max_memory_mb", 8192),
                )
            else:
                ingestor = HuggingFaceStreamIngestor(
                    dataset_name=s_cfg.dataset_name,
                    subset=s_cfg.subset,
                    skip_docs=skip_docs_count,
                    filters=getattr(s_cfg, "filters", {}),
                )
                doc_stream = ingestor.stream_documents()
        else:
            print(f"  Skipping '{s_name}' (no valid local path or dataset name configured)")
            continue

        prepared_sources[s_name] = (s_cfg.domain, doc_stream)

    # Execute Multi-Process Parallel Sharding Engine
    engine = ParallelShardingEngine(
        tokenizer_path=tokenizer_path,
        output_base_dir=output_base_dir,
        tokens_per_shard=tokens_per_shard,
        dtype=config.tokenizer.dtype,
        split_config={"train": config.split.train, "val": config.split.val, "test": config.split.test},
        enable_dedup=config.deduplication.exact_hash,
        enable_decontam=config.decontamination.check_contamination,
        num_workers=num_workers,
        queue_size=32,
        batch_size=256,
    )

    result = engine.run_pipeline(
        sources=prepared_sources,
        domain_targets=domain_targets,
        max_shards=max_shards,
    )

    # 3. Generate Corpus Manifest
    manifest_path = os.path.join(output_base_dir, "corpus_manifest.json")
    tokenizer_info = {
        "path": config.tokenizer.path,
        "vocab_size": config.tokenizer.vocab_size,
        "dtype": config.tokenizer.dtype,
    }
    
    # Map domain reports
    domain_reports = {}
    for dom in result["domain_tokens"]:
        dom_shards = [s for s in result["shards"] if s.get("domain") == dom]
        docs_seen = result["total_docs_seen"]
        docs_kept = result["total_docs_kept"]
        docs_filtered = max(0, docs_seen - docs_kept)
        
        # Collect applied filter provenance for this domain
        applied_filters = {}
        for s_k, s_v in config.sources.items():
            if s_v.domain == dom:
                if s_v.filters:
                    applied_filters[s_k] = s_v.filters
                for sub in s_v.sub_sources:
                    if getattr(sub, "filters", None):
                        applied_filters[sub.name] = sub.filters

        domain_reports[dom] = {
            "domain": dom,
            "total_tokens": result["domain_tokens"][dom],
            "total_shards": len(dom_shards),
            "documents_seen": docs_seen,
            "documents_kept": docs_kept,
            "documents_filtered": docs_filtered,
            "applied_filters": applied_filters,
            "dedup_stats": {"exact_duplicates_removed": docs_filtered, "near_duplicates_removed": 0},
            "shards": dom_shards,
        }

    manifest = CorpusManifestGenerator.generate_manifest(
        output_path=manifest_path,
        tokenizer_info=tokenizer_info,
        domain_reports=domain_reports,
    )

    print("=" * 80)
    print("🎉 DATA CURATION & SHARDING COMPLETE!")
    print(f"  • Total Tokens       : {manifest['summary']['total_tokens']:,}")
    print(f"  • Total Shards       : {manifest['summary']['total_shards']:,}")
    print(f"  • Corpus Manifest    : {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
