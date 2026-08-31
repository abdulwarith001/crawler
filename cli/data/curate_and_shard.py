#!/usr/bin/env python3
"""
CLI entrypoint to execute the 8-Stage Data Curation, Deduplication, Decontamination, and Sharding Pipeline.

Usage:
    PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml
    PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml --source african_data
"""

import argparse
import glob
import os
import sys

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
    CorpusManifestGenerator,
    DataPipelineConfig,
    DataPipelineOrchestrator,
    HuggingFaceStreamIngestor,
    LocalCorpusIngestor,
)
from llm.tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description="8-Stage Data Curation & Sharding Engine")
    parser.add_argument("--config", type=str, default="config/yaml/data_pipeline.yaml", help="Path to data_pipeline.yaml")
    parser.add_argument("--source", type=str, default=None, help="Execute specific source only")
    parser.add_argument("--tokens-per-shard", type=int, default=None, help="Override tokens per shard")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output base dir")

    args = parser.parse_args()

    print("=" * 80)
    print("      🚀 PRODUCTION 8-STAGE DATA CURATION & SHARDING ENGINE")
    print("=" * 80)
    print(f"  Configuration File : {args.config}")

    config = DataPipelineConfig.from_yaml(args.config)
    output_base_dir = args.output_dir or config.sharding.output_base_dir
    tokens_per_shard = args.tokens_per_shard or config.sharding.tokens_per_shard

    print(f"  Output Base Dir    : {output_base_dir}")
    print(f"  Tokens / Shard     : {tokens_per_shard:,}")
    print(f"  Tokenizer Model    : {config.tokenizer.path} (Vocab: {config.tokenizer.vocab_size:,})")
    print("=" * 80)
    print()

    # Load Tokenizer if exists or initialize fallback
    try:
        tokenizer = Tokenizer.from_directory(config.tokenizer.path)
    except Exception:
        tokenizer = Tokenizer()

    sources_to_run = [args.source] if args.source else list(config.sources.keys())
    domain_reports = {}

    for s_name in sources_to_run:
        if s_name not in config.sources:
            print(f"⚠️ Source '{s_name}' not found in configuration.")
            continue

        s_cfg = config.sources[s_name]
        print(f"📦 Processing Source: '{s_name}' [Domain: {s_cfg.domain.upper()}] ...")

        # 1. Ingest Stream
        if s_cfg.sub_sources:
            print(f"  ℹ️ Streaming composite multi-source pool ({len(s_cfg.sub_sources)} sub-sources)...")
            streams = []
            for sub in s_cfg.sub_sources:
                if sub.type == "local" and sub.input_path and (os.path.exists(sub.input_path) or glob.glob(sub.input_path)):
                    print(f"    • Sub-source '{sub.name}' [Local]: {sub.input_path}")
                    sub_ingestor = LocalCorpusIngestor(sub.input_path)
                    streams.append(sub_ingestor.stream_documents())
                elif sub.dataset_name:
                    print(f"    • Sub-source '{sub.name}' [HF]: {sub.dataset_name} (weight: {sub.weight:.2f})")
                    sub_ingestor = HuggingFaceStreamIngestor(
                        dataset_name=sub.dataset_name,
                        subset=sub.subset,
                    )
                    streams.append(sub_ingestor.stream_documents())

            def composite_stream():
                for st in streams:
                    for doc in st:
                        yield doc

            doc_stream = composite_stream()
        elif s_cfg.type == "local" and s_cfg.input_path and (os.path.exists(s_cfg.input_path) or glob.glob(s_cfg.input_path)):
            ingestor = LocalCorpusIngestor(s_cfg.input_path)
            doc_stream = ingestor.stream_documents()
        elif s_cfg.fallback_dataset_name:
            print(f"  ℹ️ Local path '{s_cfg.input_path}' not found; falling back to remote stream '{s_cfg.fallback_dataset_name}'...")
            ingestor = HuggingFaceStreamIngestor(
                dataset_name=s_cfg.fallback_dataset_name,
                subset=s_cfg.subset,
            )
            doc_stream = ingestor.stream_documents()
        elif s_cfg.type in ("hf_stream", "hf_dataset") and s_cfg.dataset_name:
            if s_cfg.languages:
                STACK_V2_LANG_MAP = {
                    "python": "Python",
                    "typescript": "TypeScript",
                    "javascript": "JavaScript",
                    "rust": "Rust",
                    "cpp": "C++",
                    "c++": "C++",
                    "go": "Go",
                    "java": "Java",
                    "sql": "SQL",
                    "bash": "Shell",
                    "shell": "Shell",
                }
                streams = []
                for lang in s_cfg.languages:
                    mapped_lang = STACK_V2_LANG_MAP.get(lang.lower(), lang.capitalize())
                    ingestor = HuggingFaceStreamIngestor(
                        dataset_name=s_cfg.dataset_name,
                        subset=mapped_lang,
                    )
                    streams.append(ingestor.stream_documents())

                def multi_lang_stream():
                    for st in streams:
                        for doc in st:
                            yield doc

                doc_stream = multi_lang_stream()
            else:
                ingestor = HuggingFaceStreamIngestor(
                    dataset_name=s_cfg.dataset_name,
                    subset=s_cfg.subset,
                )
                doc_stream = ingestor.stream_documents()
        else:
            print(f"  Skipping '{s_name}' (no valid local path or dataset name configured)")
            continue

        # 2. Run 8-Stage Pipeline Orchestrator
        domain_output_dir = os.path.join(output_base_dir, s_name)
        orchestrator = DataPipelineOrchestrator(
            tokenizer=tokenizer,
            output_dir=domain_output_dir,
            domain=s_cfg.domain,
            tokens_per_shard=tokens_per_shard,
            dtype=config.tokenizer.dtype,
            enable_dedup=config.deduplication.exact_hash,
            enable_decontam=config.decontamination.check_contamination,
        )

        report = orchestrator.process_document_stream(doc_stream)
        domain_reports[s_name] = report

        print(f"  • Documents Ingested : {report['documents_seen']:,}")
        print(f"  • Documents Kept     : {report['documents_kept']:,}")
        print(f"  • Duplicates Removed : {report['dedup_stats']['exact_duplicates_removed'] + report['dedup_stats']['near_duplicates_removed']:,}")
        print(f"  • Tokens Sharded     : {report['total_tokens']:,}")
        print(f"  • Shards Generated   : {report['total_shards']}")
        print()

    # 3. Generate Corpus Manifest
    manifest_path = os.path.join(output_base_dir, "corpus_manifest.json")
    tokenizer_info = {
        "path": config.tokenizer.path,
        "vocab_size": config.tokenizer.vocab_size,
        "dtype": config.tokenizer.dtype,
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
