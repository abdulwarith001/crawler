#!/usr/bin/env python3
"""
Master Backup Script: Synchronizes crawler checkpoints, datasets, models,
tokenizer models, and configs to Hugging Face Datasets.

Usage:
  python3 scripts/backup.py --repo your-username/crawler-backup --folder checkpoints --private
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
    parser.add_argument("--folder", type=str, default="checkpoints", help="Specific folder to backup (e.g. checkpoints, output, data, or 'all'). Default: checkpoints")
    parser.add_argument("--private", action="store_true", help="Set repository to private")
    args = parser.parse_args()

    repo_id = args.repo
    folder_choice = args.folder.lower().strip()
    private_flag = "--private" if args.private else ""

    all_folders = [
        ("checkpoints", "checkpoints"),
        ("output", "output"),
        ("data", "data"),
        ("models", "models"),
        ("training", "training"),
        ("config", "config"),
    ]

    if folder_choice == "all":
        folders_to_backup = all_folders
    else:
        folders_to_backup = [(folder_choice, folder_choice)]

    cli_cmd = "hf" if shutil.which("hf") else "huggingface-cli"

    print("=" * 70)
    print(f"📦 Starting Remote Backup to HuggingFace: {repo_id} (using {cli_cmd})")
    print(f"🎯 Target Folder(s): {[f[0] for f in folders_to_backup]}")
    print("=" * 70)

    for local_folder, remote_path in folders_to_backup:
        if os.path.exists(local_folder):
            print(f"\n🚀 Syncing '{local_folder}/' -> remote '{remote_path}/'...")
            cmd = f"{cli_cmd} upload {repo_id} ./{local_folder} /{remote_path} --repo-type=dataset {private_flag}"
            run_command(cmd)
        else:
            print(f"⏩ Skipping '{local_folder}/' (folder does not exist).")

    print("\n✅ Backup synchronization process completed!")


if __name__ == "__main__":
    main()
