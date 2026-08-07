#!/usr/bin/env python3
"""
Master Restore Script: Downloads and restores crawler output, binary data streams,
tokenizer models, checkpoints, training logs, and configs from Hugging Face Datasets.

Usage:
  # Restore latest snapshot
  python3 backup/restore.py --repo your-username/crawler-backup

  # Restore a specific past version by commit SHA
  python3 backup/restore.py --repo your-username/crawler-backup --revision a1b2c3d4
"""

import argparse
import os
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("❌ Error: huggingface_hub is not installed. Please run: pip install huggingface_hub")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore crawler datasets, checkpoints, and models from HuggingFace.")
    parser.add_argument("--repo", type=str, required=True, help="HuggingFace repo ID (e.g. username/crawler-backup)")
    parser.add_argument("--revision", type=str, default=None, help="Optional git revision / commit SHA / tag to restore from")
    parser.add_argument("--target", type=str, default=".", help="Local destination directory (default: current directory)")
    args = parser.parse_args()

    repo_id = args.repo
    revision = args.revision
    target_dir = os.path.abspath(args.target)

    print("=" * 70)
    print(f"🔄 Starting Master Dataset & Checkpoint Restore from HuggingFace")
    print(f"   Repository: {repo_id}")
    if revision:
        print(f"   Revision / Commit: {revision}")
    print(f"   Destination: {target_dir}")
    print("=" * 70)

    try:
        downloaded_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=target_dir,
            resume_download=True,
        )
        print(f"\n✅ Restore successful! Data synced to: '{downloaded_path}'")
    except Exception as e:
        print(f"\n❌ Error during restore: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
