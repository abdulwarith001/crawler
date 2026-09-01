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
    parser.add_argument("--max-shards", type=int, default=None, help="Max number of binary shards to generate per source")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output base dir")

    args = parser.parse_args()

    print("=" * 80)
    print("      🚀 PRODUCTION 8-STAGE DATA CURATION & SHARDING ENGINE")
    print("=" * 80)
    print(f"  Configuration File : {args.config}")

    config = DataPipelineConfig.from_yaml(args.config)
    output_base_dir = args.output_dir or config.sharding.output_base_dir
    tokens_per_shard = args.tokens_per_shard or config.sharding.tokens_per_shard
    max_shards = args.max_shards if args.max_shards is not None else config.sharding.max_shards

    print(f"  Output Base Dir    : {output_base_dir}")
    print(f"  Tokens / Shard     : {tokens_per_shard:,}")
    if hasattr(config, "corpus") and hasattr(config.corpus, "target_tokens"):
        print(f"  Target Corpus      : {config.corpus.target_tokens:,} tokens ({config.corpus.target_tokens / 1e12:.2f}T tokens)")
    if hasattr(config, "split") and config.split:
        print(f"  Split Partition    : {config.split.train * 100:.1f}% Train | {config.split.val * 100:.1f}% Val | {config.split.test * 100:.1f}% Test")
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

    try:
        from tokenizers import Tokenizer as HFTokenizer
        if os.path.exists(tok_json):
            hf_tok = HFTokenizer.from_file(tok_json)
            class FastTokenizerWrapper:
                def __init__(self, raw_tok):
                    self.raw = raw_tok
                def encode(self, text, allowed_special=True):
                    return self.raw.encode(text).ids
                def encode_batch(self, texts, allowed_special=True):
                    encodings = self.raw.encode_batch(texts)
                    return [e.ids for e in encodings]
                def decode(self, ids, skip_special_tokens=False):
                    return self.raw.decode(ids, skip_special_tokens=skip_special_tokens)
            tokenizer = FastTokenizerWrapper(hf_tok)
            print(f"  [Tokenizer Engine] Loaded Fast Rust Tokenizer from '{tok_json}' (Vocab: {hf_tok.get_vocab_size():,}) [✔]")
        else:
            tokenizer = Tokenizer.load(tokenizer_path)
            print(f"  [Tokenizer Engine] Loaded Custom Tokenizer from '{tokenizer_path}' [✔]")
    except Exception as e:
        try:
            tokenizer = Tokenizer.load(tokenizer_path)
            print(f"  [Tokenizer Engine] Loaded Custom Tokenizer from '{tokenizer_path}' [✔]")
        except Exception as err:
            print(f"\n❌ FATAL ERROR: Failed to load tokenizer from '{tokenizer_path}': {err}", file=sys.stderr)
            sys.exit(1)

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
        source_target_tokens = None
        if hasattr(config, "corpus") and hasattr(config.corpus, "target_tokens") and config.corpus.target_tokens:
            source_target_tokens = int(config.corpus.target_tokens * s_cfg.mixture_weight)

        orchestrator = DataPipelineOrchestrator(
            tokenizer=tokenizer,
            output_dir=domain_output_dir,
            domain=s_cfg.domain,
            tokens_per_shard=tokens_per_shard,
            dtype=config.tokenizer.dtype,
            enable_dedup=config.deduplication.exact_hash,
            enable_decontam=config.decontamination.check_contamination,
            max_shards=max_shards,
            split=config.split,
            target_tokens=source_target_tokens,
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
