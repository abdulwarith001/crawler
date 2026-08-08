#!/usr/bin/env python3
"""
Master Backup Script: Synchronizes pipeline outputs, checkpoints, and trained
models to Hugging Face Datasets.

Supports both Python API (`huggingface_hub`) and CLI (`hf`).
Includes resilient sub-item chunking to handle multi-gigabyte folders (10GB+) without timeouts.

Usage:
  # 1. Standard backup using Python API (recommended for large files & reliability):
  python3 backup/backup.py --repo your-username/crawler-backup --method api --private

  # 2. Backup using hf CLI binary:
  python3 backup/backup.py --repo your-username/crawler-backup --method cli --private

  # 3. Backup specific stages:
  python3 backup/backup.py --repo your-username/crawler-backup --only corpus datasets binary_data checkpoints models --private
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


def find_hf_cli() -> str:
    """Find location of 'hf' executable strictly."""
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
    """Upload using huggingface_hub Python library with resilient item-by-item chunking."""
    try:
        from huggingface_hub import HfApi, create_repo
        api = HfApi(token=token if token else None)

        print(f"  └─ Creating dataset repository '{repo_id}' if needed...")
        try:
            create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=token if token else None)
        except Exception:
            pass

        if not os.path.exists(local_folder):
            print(f"  └─ Local path '{local_folder}' does not exist.")
            return False

        # If local_folder is a single file
        if os.path.isfile(local_folder):
            print(f"  └─ Uploading single file '{local_folder}'...")
            api.upload_file(
                path_or_fileobj=local_folder,
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="dataset",
                token=token if token else None,
            )
            return True

        sub_items = [os.path.join(local_folder, item) for item in os.listdir(local_folder)]
        sub_items = [item for item in sub_items if not os.path.basename(item).startswith(".")]

        if not sub_items:
            print(f"  └─ No files found in '{local_folder}'.")
            return True

        # For large parent directories, split into resilient per-item uploads
        if len(sub_items) > 1:
            print(f"  └─ Splitting upload across {len(sub_items)} items/subfolders for maximum stability...")
            success_count = 0
            for item in sorted(sub_items):
                rel_name = os.path.basename(item)
                item_remote_path = f"{remote_path}/{rel_name}".strip("/")

                if os.path.isdir(item):
                    print(f"\n  👉 Syncing subfolder: '{item}/' -> '/{item_remote_path}'...")
                    try:
                        api.upload_folder(
                            folder_path=item,
                            path_in_repo=item_remote_path,
                            repo_id=repo_id,
                            repo_type="dataset",
                            token=token if token else None,
                        )
                        success_count += 1
                        print(f"  ✓ Subfolder '{rel_name}' uploaded successfully.")
                    except Exception as err:
                        print(f"  ⚠️  Subfolder upload warning on '{rel_name}': {err}")
                else:
                    print(f"  👉 Syncing file: '{rel_name}'...")
                    try:
                        api.upload_file(
                            path_or_fileobj=item,
                            path_in_repo=item_remote_path,
                            repo_id=repo_id,
                            repo_type="dataset",
                            token=token if token else None,
                        )
                        success_count += 1
                        print(f"  ✓ File '{rel_name}' uploaded successfully.")
                    except Exception as err:
                        print(f"  ⚠️  File upload warning on '{rel_name}': {err}")

            return success_count > 0

        # Single item upload
        print(f"  └─ Streaming upload of '{local_folder}/' to '/{remote_path}'...")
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
    parser.add_argument(
        "--method",
        "-m",
        type=str,
        choices=["api", "cli"],
        default="api",
        help="Upload method: 'api' (Python huggingface_hub API, recommended for large files) or 'cli' (hf CLI binary)",
    )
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
    method = args.method
    private_flag = "--private" if args.private else ""
    token = os.getenv("HF_TOKEN", "")
    token_flag = f"--token {token}" if token else ""

    folders_to_backup = resolve_folders(config, args.only, args.all, args.exclude)

    if not folders_to_backup:
        print("⚠️  No folders resolved for backup. Check backup_config.json or use --all / --only flags.")
        return

    hf_path = ""
    if method == "cli":
        hf_path = find_hf_cli()
        if not hf_path:
            print("\n❌ Error: 'hf' CLI binary is not installed or not found in PATH.")
            print("To install it, run:")
            print("    pip install -U \"huggingface_hub[cli]\"\n")
            print("Or switch to Python API mode:")
            print("    python3 backup/backup.py --repo " + repo_id + " --method api\n")
            sys.exit(1)

    print("=" * 70)
    print(f"📦 Starting Remote Backup to HuggingFace: {repo_id}")
    print(f"🔧 Upload Method   : {method.upper()} ({'Python huggingface_hub API (chunked resilient)' if method == 'api' else 'hf CLI binary'})")
    print(f"🎯 Target Folder(s): {[f[0] for f in folders_to_backup]}")
    if args.exclude:
        print(f"🚫 Excluded Stages : {args.exclude}")
    print("=" * 70)

    if not token and method == "cli":
        print("\n💡 NOTE: If you receive a '401 Unauthorized' error, ensure you are logged in via:")
        print("     hf auth login   (or set environment variable export HF_TOKEN=hf_...)")
        print("=" * 70)

    any_success = False
    skipped = []
    for local_folder, remote_path in folders_to_backup:
        if os.path.exists(local_folder):
            print(f"\n🚀 Syncing '{local_folder}/' -> remote '{remote_path}/'...")
            success = False

            if method == "cli":
                cmd = f"{hf_path} upload {repo_id} ./{local_folder} /{remote_path} --repo-type=dataset {private_flag} {token_flag}".strip()
                code = run_command(cmd)
                if code == 0:
                    success = True

            if not success:
                if method == "cli":
                    print("  └─ CLI mode failed/timed out. Auto-switching to resilient Python API chunked upload...")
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
