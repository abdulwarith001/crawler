#!/usr/bin/env python3
"""
Master Backup Script: Synchronizes pipeline outputs, checkpoints, and trained
models to Hugging Face Datasets or Model Hub.

Supports both HuggingFace CLI (`huggingface-cli` / `hf`) and native `huggingface_hub` Python API fallback.

Usage:
  # Backup all enabled stages from backup_config.json
  python3 backup/backup.py --repo your-username/crawler-backup --private

  # Override config — backup ONLY specific stages
  python3 backup/backup.py --repo your-username/crawler-backup --only corpus checkpoints models --private

  # Override config — backup everything regardless of config
  python3 backup/backup.py --repo your-username/crawler-backup --all --exclude raw training rejected --private
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Tuple


BACKUP_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "backup_config.json")


def load_config() -> Dict:
    """Load backup configuration from backup_config.json."""
    if not os.path.exists(BACKUP_CONFIG_PATH):
        print(f"⚠️  No backup_config.json found at {BACKUP_CONFIG_PATH}. Using defaults.")
        return {"stages": {}}
    with open(BACKUP_CONFIG_PATH, "r") as f:
        return json.load(f)


def resolve_folders(config: Dict, only: List[str], all_flag: bool, exclude: List[str]) -> List[Tuple[str, str]]:
    """
    Resolve which folders to back up based on config, --only, --all, and --exclude flags.
    """
    stages = config.get("stages", {})
    folders: List[Tuple[str, str]] = []

    if only:
        for stage_name in only:
            if stage_name in stages:
                for p in stages[stage_name].get("paths", []):
                    folders.append((p, p))
            else:
                folders.append((stage_name, stage_name))
    elif all_flag:
        for stage_name, stage_cfg in stages.items():
            if stage_name in exclude:
                continue
            for p in stage_cfg.get("paths", []):
                folders.append((p, p))
    else:
        for stage_name, stage_cfg in stages.items():
            if not stage_cfg.get("enabled", False):
                continue
            if stage_name in exclude:
                continue
            for p in stage_cfg.get("paths", []):
                folders.append((p, p))

    return folders


def find_cli_command() -> str:
    """Find location of 'hf' executable."""
    # 1. System PATH
    path = shutil.which("hf")
    if path:
        return path

    # 2. Python environment bin directory
    py_dir = os.path.dirname(sys.executable)
    path = os.path.join(py_dir, "hf")
    if os.path.exists(path):
        return path

    # 3. User local bin directory
    local_bin = os.path.expanduser("~/.local/bin")
    path = os.path.join(local_bin, "hf")
    if os.path.exists(path):
        return path

    return ""


def upload_via_python_api(repo_id: str, local_folder: str, remote_path: str, private: bool, token: str) -> bool:
    """Fallback upload using huggingface_hub Python library."""
    try:
        from huggingface_hub import HfApi, create_repo
        api = HfApi(token=token if token else None)

        print(f"  └─ (Python API) Creating repository '{repo_id}' if needed...")
        try:
            create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=token if token else None)
        except Exception:
            pass

        print(f"  └─ (Python API) Uploading '{local_folder}/' to '/{remote_path}'...")
        api.upload_folder(
            folder_path=local_folder,
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            token=token if token else None,
        )
        return True
    except ImportError:
        print("❌ Error: 'huggingface_hub' Python library is not installed.")
        print("   Please install it via:  pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"⚠️  Python API upload failed: {e}")
        return False


def run_command(cmd: str) -> int:
    print(f"\n[Backup] Executing: {cmd}")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        print(f"⚠️ Warning: Command failed with exit code {res.returncode}")
    return res.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backup pipeline outputs, checkpoints, and models to HuggingFace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo", type=str, required=True, help="HuggingFace repo ID (e.g. username/v1-backup)")
    parser.add_argument("--private", action="store_true", help="Set repository to private")
    parser.add_argument("--all", action="store_true", help="Backup ALL stages regardless of config enabled flag")
    parser.add_argument("--only", nargs="+", default=[], metavar="STAGE",
                        help="Backup ONLY these specific stages (overrides config). E.g.: --only corpus checkpoints models")
    parser.add_argument("--exclude", nargs="+", default=[], metavar="STAGE",
                        help="Exclude these stages from backup. E.g.: --exclude raw training rejected")
    parser.add_argument("--list", action="store_true", help="List all available stages and their status, then exit")
    args = parser.parse_args()

    config = load_config()

    if args.list:
        stages = config.get("stages", {})
        print("\n📋 Available Backup Stages:\n")
        print(f"  {'Stage':<16} {'Enabled':<10} {'Paths':<40} Description")
        print(f"  {'─' * 14}   {'─' * 8}   {'─' * 38}   {'─' * 30}")
        for name, cfg in stages.items():
            enabled = "✅ Yes" if cfg.get("enabled", False) else "❌ No"
            paths = ", ".join(cfg.get("paths", []))
            desc = cfg.get("description", "")
            print(f"  {name:<16} {enabled:<10} {paths:<40} {desc}")
        print()
        return

    repo_id = args.repo
    private_flag = "--private" if args.private else ""
    token = os.getenv("HF_TOKEN", "")
    token_flag = f"--token {token}" if token else ""

    folders_to_backup = resolve_folders(config, args.only, args.all, args.exclude)

    if not folders_to_backup:
        print("⚠️  No folders resolved for backup. Check backup_config.json or use --all / --only flags.")
        return

    cli_cmd = find_cli_command()
    using_cli = bool(cli_cmd)

    print("=" * 70)
    print(f"📦 Starting Remote Backup to HuggingFace: {repo_id}")
    print(f"🔧 Upload Method   : {'CLI (' + cli_cmd + ')' if using_cli else 'Python API (huggingface_hub)'}")
    print(f"🎯 Target Folder(s): {[f[0] for f in folders_to_backup]}")
    if args.exclude:
        print(f"🚫 Excluded Stages : {args.exclude}")
    print("=" * 70)

    if not token and not using_cli:
        print("\n💡 NOTE: If you receive a '401 Unauthorized' error, set your token via:")
        print("     export HF_TOKEN=hf_...")
        print("=" * 70)

    any_success = False
    skipped = []
    for local_folder, remote_path in folders_to_backup:
        if os.path.exists(local_folder):
            print(f"\n🚀 Syncing '{local_folder}/' -> remote '{remote_path}/'...")
            success = False

            if using_cli:
                cmd = f"{cli_cmd} upload {repo_id} ./{local_folder} /{remote_path} --repo-type=dataset {private_flag} {token_flag}".strip()
                code = run_command(cmd)
                if code == 0:
                    success = True

            # If CLI is missing or failed, fall back to Python API
            if not success:
                print("  └─ Falling back to Python API upload (huggingface_hub)...")
                success = upload_via_python_api(repo_id, local_folder, remote_path, args.private, token)

            if success:
                any_success = True
        else:
            skipped.append(local_folder)
            print(f"⏩ Skipping '{local_folder}/' (folder does not exist yet).")

    print("\n" + "=" * 70)
    if any_success:
        print("✅ Backup synchronization completed successfully!")
    else:
        print("⚠️  No folders were backed up (all skipped or failed).")
    if skipped:
        print(f"⏩ Skipped (not found): {skipped}")
    print("=" * 70)


if __name__ == "__main__":
    main()
