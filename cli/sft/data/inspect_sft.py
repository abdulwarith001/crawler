#!/usr/bin/env python3
"""
CLI Diagnostic Viewer for SFT Datasets, Candidate Pools & Manifests.
"""

import argparse
import json
import os
import sys
from typing import List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect SFT Datasets & Manifests")
    parser.add_argument("--file", "-f", type=str, default="data/sft/final/train.jsonl", help="Target JSONL file")
    parser.add_argument("--manifest", "-m", type=str, default="data/sft/final/manifest.json", help="Target manifest.json")
    parser.add_argument("--count", "-n", type=int, default=3, help="Number of samples to print")
    args = parser.parse_args(args_list)

    if os.path.exists(args.manifest):
        print("================================================================")
        print("                   📜 SFT DATASET MANIFEST                      ")
        print("================================================================")
        with open(args.manifest, "r", encoding="utf-8") as f:
            m_data = json.load(f)
            print(f"Dataset Version : {m_data.get('dataset_version')}")
            print(f"Timestamp       : {m_data.get('timestamp_utc')}")
            print(f"Total Samples   : {m_data.get('summary', {}).get('total_retained_samples'):,}")
            print(f"Total Tokens    : {m_data.get('summary', {}).get('total_tokens'):,}")
            print(f"Train / Val     : {m_data.get('summary', {}).get('train_samples'):,} / {m_data.get('summary', {}).get('validation_samples'):,}")
        print("================================================================\n")

    if not os.path.exists(args.file):
        print(f"⚠️ Target file '{args.file}' does not exist.")
        return 0

    print(f"🔍 Displaying top {args.count} samples from '{args.file}':\n")
    with open(args.file, "r", encoding="utf-8") as f:
        printed = 0
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            print(f"--- [Sample {printed + 1} | ID: {rec.get('id', 'N/A')}] ---")
            for msg in rec.get("messages", []):
                role = msg.get("role", "unknown").upper()
                content = msg.get("content", "").strip()
                # Truncate very long content for inspection
                display_content = content[:300] + "... [truncated]" if len(content) > 300 else content
                print(f"  {role}:\n    {display_content}\n")
            print()
            printed += 1
            if printed >= args.count:
                break

    return 0


if __name__ == "__main__":
    sys.exit(main())
