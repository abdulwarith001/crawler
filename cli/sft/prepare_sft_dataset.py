"""
CLI Tool for Fetching, Adapting, Filtering, Deduplicating, and Preparing SFT Datasets with Automatic YAML Loading & Validation.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

from llm.config.yaml_config import (
    ConfigurationError,
    load_yaml_config,
    merge_cli_args,
    validate_required_config,
)
from llm.sft.adapters.codefeedback import CodeFeedbackAdapter
from llm.sft.adapters.metamath import MetaMathAdapter
from llm.sft.adapters.oasst import OASSTAdapter
from llm.sft.adapters.slimorca import SlimOrcaAdapter
from llm.sft.adapters.ultrachat import UltraChatAdapter
from llm.sft.formatting import SFTFormatter
from llm.sft.mixture import Deduplicator, MixtureConfig
from llm.sft.quality import QualityStats, SFTQualityFilter
from llm.tokenizer.tokenizer import Tokenizer


def process_raw_dataset_file(
    input_file: str,
    source_name: str,
    adapter: Any,
    quality_filter: SFTQualityFilter,
    deduplicator: Deduplicator,
    stats: QualityStats,
    tokenizer: Tokenizer,
    target_token_limit: int,
) -> List[Dict[str, Any]]:
    if not os.path.exists(input_file):
        print(f"[PrepareSFT Warning] Input dataset file '{input_file}' not found. Skipping {source_name}.")
        return []

    prepared_records = []
    source_tokens = 0

    with open(input_file, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if source_tokens >= target_token_limit:
                break

            line_str = line.strip()
            if not line_str:
                continue

            try:
                raw_record = json.loads(line_str)
            except Exception:
                stats.log_rejection("json_parse_error", source_name)
                continue

            adapted = adapter.adapt(raw_record)
            if not adapted:
                stats.log_rejection("adapter_returned_none", source_name)
                continue

            is_valid, reason = quality_filter.validate_conversation(adapted)
            if not is_valid:
                stats.log_rejection(reason or "invalid_quality", source_name)
                continue

            # Check deduplication
            if deduplicator.is_exact_duplicate(adapted):
                stats.log_rejection("exact_duplicate", source_name)
                continue

            if deduplicator.is_near_duplicate(adapted):
                stats.log_rejection("near_duplicate", source_name)
                continue

            # Turn-preserving truncation
            truncated_msgs, token_cnt, asst_token_cnt, hit_limit = quality_filter.truncate_preserving_turns(
                messages=adapted,
                tokenizer=tokenizer,
                formatter=SFTFormatter,
                max_context_length=1024,
            )

            if not truncated_msgs:
                stats.log_rejection("exceeds_context_window", source_name)
                continue

            stats.log_acceptance(token_cnt, asst_token_cnt, hit_limit, source_name)
            source_tokens += token_cnt

            sample_id = f"sft_{source_name}_{len(prepared_records)+1:06d}"
            prepared_records.append({
                "id": sample_id,
                "source": source_name,
                "messages": truncated_msgs,
                "token_count": token_cnt,
                "assistant_token_count": asst_token_cnt,
            })

    return prepared_records


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 SFT Dataset Preparation CLI")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft.yaml", help="Path to SFT YAML config file")
    parser.add_argument("--output", "-o", type=str, default="data/sft_prepared.jsonl", help="Target output JSONL path")
    parser.add_argument("--report", "-r", type=str, default="data/sft_prep_report.json", help="Target report JSON path")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--target-tokens", type=int, default=None, help="Target token count across dataset (default: 20M)")
    parser.add_argument("--raw-dir", type=str, default="data/raw_sft", help="Directory containing raw jsonl files")
    parser.add_argument("--ultrachat-ratio", type=float, default=None, help="UltraChat mixture ratio")
    parser.add_argument("--slimorca-ratio", type=float, default=None, help="SlimOrca mixture ratio")
    parser.add_argument("--codefeedback-ratio", type=float, default=None, help="CodeFeedback mixture ratio")
    parser.add_argument("--oasst-ratio", type=float, default=None, help="OASST mixture ratio")
    parser.add_argument("--metamath-ratio", type=float, default=None, help="MetaMath mixture ratio")

    args = parser.parse_args(args_list)

    yaml_cfg = load_yaml_config(args.config)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    tokenizer_path = resolved.get("tokenizer") or "models/v1/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    print(f"[PrepareSFT] Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    target_tokens = int(resolved.get("target_tokens", 20_000_000))
    mixture_dict = resolved.get("mixture", {})
    if not isinstance(mixture_dict, dict):
        mixture_dict = {}

    if resolved.get("ultrachat_ratio") is not None:
        mixture_dict["ultrachat_ratio"] = float(resolved["ultrachat_ratio"])
    if resolved.get("slimorca_ratio") is not None:
        mixture_dict["slimorca_ratio"] = float(resolved["slimorca_ratio"])
    if resolved.get("codefeedback_ratio") is not None:
        mixture_dict["codefeedback_ratio"] = float(resolved["codefeedback_ratio"])
    if resolved.get("oasst_ratio") is not None:
        mixture_dict["oasst_ratio"] = float(resolved["oasst_ratio"])
    if resolved.get("metamath_ratio") is not None:
        mixture_dict["metamath_ratio"] = float(resolved["metamath_ratio"])

    mixture_cfg = MixtureConfig(
        target_tokens=target_tokens,
        ultrachat_ratio=float(mixture_dict.get("ultrachat_ratio", 0.20)),
        slimorca_ratio=float(mixture_dict.get("slimorca_ratio", 0.20)),
        codefeedback_ratio=float(mixture_dict.get("codefeedback_ratio", 0.25)),
        oasst_ratio=float(mixture_dict.get("oasst_ratio", 0.15)),
        metamath_ratio=float(mixture_dict.get("metamath_ratio", 0.10)),
    )

    quality_filter = SFTQualityFilter()
    deduplicator = Deduplicator()
    stats = QualityStats()

    raw_dir = resolved.get("raw_dir", "data/raw_sft")
    adapters = {
        "ultrachat": (UltraChatAdapter(), os.path.join(raw_dir, "ultrachat.jsonl")),
        "slimorca": (SlimOrcaAdapter(), os.path.join(raw_dir, "slimorca.jsonl")),
        "codefeedback": (CodeFeedbackAdapter(), os.path.join(raw_dir, "codefeedback.jsonl")),
        "oasst": (OASSTAdapter(), os.path.join(raw_dir, "oasst.jsonl")),
        "metamath": (MetaMathAdapter(), os.path.join(raw_dir, "metamath.jsonl")),
    }

    all_samples = []

    for source_name, (adapter, raw_path) in adapters.items():
        limit = mixture_cfg.get_target_tokens_for_source(source_name)
        print(f"[PrepareSFT] Processing '{source_name}' (Target tokens: {limit:,})...")
        samples = process_raw_dataset_file(
            input_file=raw_path,
            source_name=source_name,
            adapter=adapter,
            quality_filter=quality_filter,
            deduplicator=deduplicator,
            stats=stats,
            tokenizer=tokenizer,
            target_token_limit=limit,
        )
        all_samples.extend(samples)

    output_path = resolved.get("output", "data/sft_prepared.jsonl")
    report_path = resolved.get("report", "data/sft_prep_report.json")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    report_data = stats.to_dict()
    report_data["exact_duplicates_removed"] = deduplicator.exact_duplicates_removed
    report_data["near_duplicates_removed"] = deduplicator.near_duplicates_removed
    report_data["total_prepared_samples"] = len(all_samples)

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print("\n" + "=" * 60)
    print("SFT DATASET PREPARATION REPORT")
    print("=" * 60)
    print(f"Output File           : {output_path}")
    print(f"Prepared Samples      : {len(all_samples):,}")
    print(f"Total Tokens          : {stats.total_tokens:,}")
    print(f"Assistant Tokens      : {stats.assistant_tokens:,}")
    print(f"Avg Conv Length       : {report_data['average_conversation_length']} tokens")
    print(f"Exact Dups Removed    : {deduplicator.exact_duplicates_removed:,}")
    print(f"Near Dups Removed     : {deduplicator.near_duplicates_removed:,}")
    print(f"Rejection Breakdown   : {stats.rejection_reasons}")
    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
