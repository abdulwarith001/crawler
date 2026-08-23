"""
Visual Inspection CLI Tool for SFT Assistant-Only Loss Masking Verification.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


def inspect_sample(
    sample_jsonl: str,
    tokenizer: Tokenizer,
    sample_index: int = 0,
) -> Dict[str, Any]:
    """
    Inspect a single conversation sample from JSONL file and display visual token alignment.
    
    Returns:
        Dict containing summary statistics and token data.
    """
    if not os.path.exists(sample_jsonl):
        raise FileNotFoundError(f"JSONL file not found: '{sample_jsonl}'")

    records = []
    with open(sample_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))

    if not records:
        raise ValueError(f"JSONL dataset file '{sample_jsonl}' contains 0 records.")

    sample = records[sample_index % len(records)]
    messages = sample.get("messages", [])

    if not messages:
        raise ValueError(f"Sample index {sample_index} contains no 'messages' array.")

    tensors = SFTMaskingEngine.build_sft_tensors(
        messages=messages,
        tokenizer=tokenizer,
        formatter=SFTFormatter,
        max_context_length=1024,
    )

    input_ids = tensors["input_ids"]
    target_ids = tensors["target_ids"]

    # Explicit assertions to ensure non-empty valid output
    assert len(input_ids) > 0, "Failed: build_sft_tensors produced 0 input tokens!"
    assert len(target_ids) > 0, "Failed: build_sft_tensors produced 0 target tokens!"
    assert len(input_ids) == len(target_ids), f"Length mismatch: input_ids ({len(input_ids)}) vs target_ids ({len(target_ids)})!"

    print("\n" + "=" * 75)
    print(f"SFT SAMPLE VISUAL INSPECTION (Sample {sample_index+1} of {len(records)})")
    print(f"Sample ID: {sample.get('id', 'N/A')} | Source: {sample.get('source', 'N/A')}")
    print("=" * 75)

    print(f"{'POS':<5} | {'INPUT TOKEN ID':<15} | {'DECODED STRING':<25} | {'TARGET ID (LOSS MASK)':<22}")
    print("-" * 75)

    masked_count = 0
    unmasked_count = 0
    token_rows = []

    for pos, (inp_id, tgt_id) in enumerate(zip(input_ids, target_ids)):
        tok_str = tokenizer.decode([inp_id], skip_special_tokens=False)
        tgt_str = str(tgt_id) if tgt_id != -100 else "-100 [MASKED]"

        if tgt_id == -100:
            masked_count += 1
        else:
            unmasked_count += 1

        row_info = {
            "pos": pos,
            "input_id": inp_id,
            "token_str": tok_str,
            "target_id": tgt_id,
        }
        token_rows.append(row_info)

        print(f"{pos:<5} | {inp_id:<15} | {repr(tok_str):<25} | {tgt_str:<22}")

    print("-" * 75)
    print(f"Total Sequence Length : {len(input_ids)} tokens")
    print(f"Masked Tokens (-100)  : {masked_count} tokens (User/System prompts)")
    print(f"Unmasked Targets      : {unmasked_count} tokens (Assistant responses)")
    print("=" * 75 + "\n")

    # Strict assertion: Assistant response must contribute to loss
    assert unmasked_count > 0, "Failed: 0 assistant tokens included in loss calculation!"
    assert len(token_rows) > 0, "Failed: Inspector produced 0 token rows!"

    return {
        "sample_id": sample.get("id"),
        "total_tokens": len(input_ids),
        "masked_count": masked_count,
        "unmasked_count": unmasked_count,
        "token_rows": token_rows,
    }


def main(args_list: list = None) -> int:
    parser = argparse.ArgumentParser(description="Visual Inspector for SFT Assistant-Only Loss Masking")
    parser.add_argument("--fixture", "-f", type=str, default="tests/fixtures/sft_tiny.jsonl", help="JSONL file to inspect")
    parser.add_argument("--index", "-i", type=int, default=0, help="Sample index to display")
    parser.add_argument("--tokenizer", "-t", type=str, default="models/v1/tokenizer", help="Tokenizer path")

    args = parser.parse_args(args_list)

    tokenizer_path = args.tokenizer
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    tokenizer = Tokenizer.load(tokenizer_path)
    inspect_sample(args.fixture, tokenizer, sample_index=args.index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
