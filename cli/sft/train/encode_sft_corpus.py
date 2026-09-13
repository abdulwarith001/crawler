"""
CLI Tool for Encoding Standardized SFT JSONL Conversations into Training Tensors with Production Error Tracking and Seeded Shuffling.
"""

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Tuple

from llm.config.yaml_config import (
    load_yaml_config,
    merge_cli_args,
    resolve_yaml_path,
    validate_required_config,
)
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


def encode_sft_jsonl(
    jsonl_path: str,
    tokenizer: Tokenizer,
    max_context_length: int = 1024,
) -> Tuple[List[dict], List[dict], int]:
    """
    Encode SFT JSONL file into tokenized samples with assistant-only loss masking.
    
    Returns:
        Tuple of (successful_samples, error_records, total_input_records)
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"SFT JSONL dataset file not found: '{jsonl_path}'")

    samples: List[dict] = []
    error_records: List[dict] = []
    total_records = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue

            total_records += 1
            try:
                rec = json.loads(line_str)
            except Exception as parse_err:
                error_records.append({
                    "line_number": line_idx,
                    "error": f"JSON parse error: {parse_err}",
                    "raw_line": line_str[:200],
                })
                continue

            messages = rec.get("messages", [])
            if not messages:
                error_records.append({
                    "line_number": line_idx,
                    "sample_id": rec.get("id", "N/A"),
                    "error": "Empty or missing 'messages' array",
                })
                continue

            try:
                tensors = SFTMaskingEngine.build_sft_tensors(
                    messages=messages,
                    tokenizer=tokenizer,
                    formatter=SFTFormatter,
                    max_context_length=max_context_length,
                )

                if not tensors["input_ids"]:
                    error_records.append({
                        "line_number": line_idx,
                        "sample_id": rec.get("id", "N/A"),
                        "error": "Encoded 0 tokens for conversation",
                    })
                    continue

                # Ensure assistant tokens exist in loss mask
                unmasked_tokens = [t for t in tensors["target_ids"] if t != SFTMaskingEngine.IGNORE_INDEX]
                if not unmasked_tokens:
                    error_records.append({
                        "line_number": line_idx,
                        "sample_id": rec.get("id", "N/A"),
                        "error": "0 assistant tokens included in loss calculation",
                    })
                    continue

                # Preserve source metadata
                tensors["id"] = rec.get("id", f"sample_{len(samples)+1:06d}")
                tensors["source"] = rec.get("source", "unknown")
                tensors["token_count"] = len(tensors["input_ids"])
                tensors["assistant_token_count"] = len(unmasked_tokens)

                samples.append(tensors)

            except Exception as enc_err:
                error_records.append({
                    "line_number": line_idx,
                    "sample_id": rec.get("id", "N/A"),
                    "error": f"Encoding error: {enc_err}",
                })

    return samples, error_records, total_records


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI SFT Corpus Token Encoding Tool")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft/sft.yaml", help="Path to SFT YAML config file")
    parser.add_argument("--input", "-i", type=str, default=None, help="Path to prepared SFT JSONL dataset")
    parser.add_argument("--output-dir", "-o", type=str, default=None, help="Output directory for SFT tensor dataset")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Tokenizer directory path")
    parser.add_argument("--context-length", "-l", type=int, default=None, help="Context sequence length")
    parser.add_argument("--val-split", type=float, default=0.05, help="Validation split ratio (default: 0.05)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for deterministic shuffling")

    args = parser.parse_args(args_list)

    cfg_path = resolve_yaml_path(args.config, subfolder="sft")
    yaml_cfg = load_yaml_config(cfg_path)
    resolved = merge_cli_args(yaml_cfg, args, parser=parser, raw_args=args_list)

    input_path = resolved.get("input") if (resolved.get("input") and os.path.exists(resolved.get("input"))) else (resolved.get("input") or resolved.get("dataset") or "data/sft_prepared.jsonl")
    output_dir = resolved.get("output_dir") or "data/sft"
    tokenizer_path = resolved.get("tokenizer") or "models/v1/tokenizer"
    context_length = int(resolved.get("context_length", 1024))
    seed = int(resolved.get("seed", 42))

    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    print(f"[EncodeSFT] Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)

    print(f"[EncodeSFT] Encoding SFT JSONL dataset from '{input_path}'...")
    samples, error_records, total_input_records = encode_sft_jsonl(
        jsonl_path=input_path,
        tokenizer=tokenizer,
        max_context_length=context_length,
    )

    print(f"[EncodeSFT] Total Records Processed : {total_input_records:,}")
    print(f"[EncodeSFT] Successfully Encoded     : {len(samples):,}")
    print(f"[EncodeSFT] Skipped / Error Records   : {len(error_records):,}")

    if not samples:
        print("❌ [EncodeSFT Error] No valid SFT samples were encoded.")
        return 1

    if len(samples) < 2:
        raise ValueError(f"SFT dataset contains only {len(samples)} valid sample(s). At least 2 samples are required for train/validation split.")

    # Deterministic Seeded Random Shuffle
    print(f"[EncodeSFT] Performing deterministic random shuffle with seed {seed}...")
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_split = float(args.val_split)
    val_count = max(1, int(len(samples) * val_split))
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]

    os.makedirs(output_dir, exist_ok=True)

    # Save training and validation tensor files
    train_file = os.path.join(output_dir, "sft_train.json")
    val_file = os.path.join(output_dir, "sft_val.json")

    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(train_samples, f)

    with open(val_file, "w", encoding="utf-8") as f:
        json.dump(val_samples, f)

    # Write encoding error log if any errors occurred
    if error_records:
        error_file = os.path.join(output_dir, "encoding_errors.jsonl")
        with open(error_file, "w", encoding="utf-8") as f:
            for err in error_records:
                f.write(json.dumps(err, ensure_ascii=False) + "\n")
        print(f"[EncodeSFT Notice] Saved {len(error_records)} error logs to '{error_file}'.")

    # Save dataset metadata manifest
    metadata = {
        "dataset_name": "sft_dataset",
        "total_input_records": total_input_records,
        "total_encoded_samples": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "skipped_records": len(error_records),
        "seed": seed,
        "context_length": context_length,
        "vocab_size": len(tokenizer.vocab),
        "train_file": train_file,
        "val_file": val_file,
    }

    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("SFT CORPUS ENCODING COMPLETED")
    print("=" * 60)
    print(f"Output Directory      : {output_dir}")
    print(f"Train Samples         : {len(train_samples):,}")
    print(f"Validation Samples    : {len(val_samples):,}")
    print(f"Error Records         : {len(error_records):,}")
    print(f"Shuffle Seed          : {seed}")
    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
