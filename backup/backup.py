#!/usr/bin/env python3
"""
Master Backup Script: Synchronizes PyTorch checkpoints, binary token data streams,
and trained models to Hugging Face Datasets or Model Hub.

Usage:
  python3 backup/backup.py --repo your-username/crawler-backup --private
"""

import argparse
import os
import shutil
import subprocess
import sys


def run_command(cmd: str) -> int:
    print(f"\n[Backup] Executing: {cmd}")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        print(f"⚠️ Warning: Command failed with exit code {res.returncode}")
    return res.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup model checkpoints, data streams, and models to HuggingFace.")
    parser.add_argument("--repo", type=str, required=True, help="HuggingFace repo ID (e.g. username/v1-backup)")
    parser.add_argument("--private", action="store_true", help="Set repository to private")
    parser.add_argument("--all", action="store_true", help="Backup all folders (output, data, models, checkpoints, training, config)")
    parser.add_argument("--folders", nargs="+", default=["checkpoints", "data", "models"], help="List of specific folders to backup (default: checkpoints data models)")
    args = parser.parse_args()

    repo_id = args.repo
    private_flag = "--private" if args.private else ""
    token = os.getenv("HF_TOKEN")
    token_flag = f"--token {token}" if token else ""

    if args.all:
        folders_to_backup = [
            ("checkpoints", "checkpoints"),
            ("data", "data"),
            ("models", "models"),
            ("output", "output"),
            ("training", "training"),
            ("config", "config"),
        ]
    else:
        folders_to_backup = [(f, f) for f in args.folders]

    cli_cmd = "hf" if shutil.which("hf") else "huggingface-cli"

    print("=" * 70)
    print(f"📦 Starting Remote Backup to HuggingFace: {repo_id} (using {cli_cmd})")
    print(f"🎯 Target Folder(s): {[f[0] for f in folders_to_backup]}")
    print("=" * 70)

    if not token:
        print("\n💡 NOTE: If you receive a '401 Unauthorized' error, ensure you are logged in via:")
        print("     hf auth login   (or set environment variable export HF_TOKEN=hf_...)")
        print("=" * 70)

    any_success = False
    for local_folder, remote_path in folders_to_backup:
        if os.path.exists(local_folder):
            print(f"\n🚀 Syncing '{local_folder}/' -> remote '{remote_path}/'...")
            cmd = f"{cli_cmd} upload {repo_id} ./{local_folder} /{remote_path} --repo-type=dataset {private_flag} {token_flag}".strip()
            code = run_command(cmd)
            if code == 0:
                any_success = True
        else:
            print(f"⏩ Skipping '{local_folder}/' (folder does not exist yet).")

    print("\n✅ Backup synchronization process completed!")


if __name__ == "__main__":
    main()
