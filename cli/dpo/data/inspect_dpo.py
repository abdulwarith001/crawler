#!/usr/bin/env python3
"""
CLI Tool: Inspect DPO Preference Dataset Pairs.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def inspect_dataset(file_path: str, num_samples: int = 3) -> None:
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print("=" * 80)
    print(f"       🔍 INSPECTING DPO DATASET: {file_path}")
    print("=" * 80)

    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            count += 1
            print(f"\n--- [SAMPLE {count}] Domain: {item.get('domain', 'general')} | Source: {item.get('source', 'custom')} ---")
            print(f"\n[PROMPT]:\n{item['prompt']}")
            print(f"\n[CHOSEN (Winner)]:\n{item['chosen']}")
            print(f"\n[REJECTED (Loser)]:\n{item['rejected']}")
            print("-" * 80)

            if count >= num_samples:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect DPO Dataset")
    parser.add_argument("--file", type=str, default="data/dpo/train.jsonl")
    parser.add_argument("--num_samples", type=int, default=3)
    args = parser.parse_args()

    inspect_dataset(args.file, args.num_samples)
