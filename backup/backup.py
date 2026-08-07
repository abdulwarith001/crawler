#!/usr/bin/env python3
"""
Master Backup Script: Synchronizes crawler output, binary data streams,
tokenizer models, checkpoints, training logs, and configs to Hugging Face Datasets.

Usage:
  python3 backup/backup.py --repo your-username/crawler-backup --private
"""

import argparse
import os
import shutil
import subprocess
import sys


def run_command(cmd: str) -> None:
    print(f"\n[Backup] Executing: {cmd}")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        print(f"⚠️ Warning: Command failed with exit code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup crawler datasets, checkpoints, and tokenizer models.")
    parser.add_argument("--repo", type=str, required=True, help="HuggingFace repo ID (e.g. username/crawler-backup)")
    parser.add_argument("--private", action="store_true", help="Set repository to private")
    args = parser.parse_args()

    repo_id = args.repo
    private_flag = "--private" if args.private else ""

    folders_to_backup = [
        ("output", "output"),
        ("data", "data"),
        ("models", "models"),
        ("checkpoints", "checkpoints"),
        ("training", "training"),
        ("config", "config"),
    ]

    cli_cmd = "hf" if shutil.which("hf") else "huggingface-cli"

    print("=" * 70)
    print(f"📦 Starting Master Remote Backup to HuggingFace: {repo_id} (using {cli_cmd})")
    print("=" * 70)

    for local_folder, remote_path in folders_to_backup:
        if os.path.exists(local_folder):
            print(f"\n🚀 Syncing '{local_folder}/' -> remote '{remote_path}/'...")
            cmd = f"{cli_cmd} upload {repo_id} ./{local_folder} /{remote_path} --repo-type=dataset {private_flag}"
            run_command(cmd)
        else:
            print(f"⏩ Skipping '{local_folder}/' (folder does not exist yet).")

    print("\n✅ Backup synchronization process completed!")


if __name__ == "__main__":
    main()
