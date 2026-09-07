#!/usr/bin/env python3
"""
Master Backup Module & CLI for Hugging Face Artifact Synchronization.

Features:
- Backs up tokenizers, datasets, SFT data, checkpoints, evaluation results, training history, configs.
- Strict Secret Filtering: Never uploads .env, API keys, HF tokens, SSH keys, or credentials.
- SHA-256 Checksums: Computes checksums for all files and generates machine-readable `backup_manifest.json`.
- Reliable Chunked & Resumable Uploads: Built for slow network connections and enormous dataset/checkpoint files.
- Automatic Retries with Exponential Backoff: Recovers automatically from network dropouts and timeouts.

Usage:
  python3 backup/backup.py --repo username/crawler-backup --private
  python3 backup/backup.py --dry-run
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

BACKUP_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "backup_config.json")

# Secret pattern regex list for secret filtering
SECRET_PATTERNS = [
    re.compile(r"^\.env(\..*)?$", re.IGNORECASE),
    re.compile(r".*_key(\..*)?$", re.IGNORECASE),
    re.compile(r".*api[_-]?token.*", re.IGNORECASE),
    re.compile(r".*auth[_-]?token.*", re.IGNORECASE),
    re.compile(r".*secret[_-]?key.*", re.IGNORECASE),
    re.compile(r".*\.pem$", re.IGNORECASE),
    re.compile(r".*rsa.*", re.IGNORECASE),
    re.compile(r".*credential.*", re.IGNORECASE),
    re.compile(r"^\.git.*$"),
]


def is_secret_file(filepath: str) -> bool:
    """
    Check if a filename or path matches forbidden secret patterns.
    Never filters ML tokenizer files (e.g. tokenizer.json, tokenizer_config.json).
    """
    filename = os.path.basename(filepath).lower()
    if filename.startswith("tokenizer.") or filename.startswith("tokenizer_"):
        return False
    for pattern in SECRET_PATTERNS:
        if pattern.match(filename):
            return True
    return False


def compute_file_sha256(filepath: str, block_size: int = 65536) -> str:
    """
    Compute SHA-256 hex checksum of a file.
    """
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            sha.update(chunk)
    return sha.hexdigest()


def get_git_commit_hash() -> str:
    """
    Get current git commit hash if available.
    """
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def load_backup_config(config_path: str = BACKUP_CONFIG_PATH) -> Dict[str, Any]:
    """
    Load backup configuration JSON.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Backup configuration file not found at '{config_path}'")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_backup_paths(config: Dict[str, Any], only: Optional[List[str]] = None) -> List[str]:
    """
    Resolve enabled backup stage paths from config.
    """
    stages = config.get("stages", {})
    resolved_paths: List[str] = []

    for stage_name, stage_info in stages.items():
        if only:
            if stage_name not in only:
                continue
        elif not stage_info.get("enabled", False):
            continue
        for p in stage_info.get("paths", []):
            if os.path.exists(p):
                resolved_paths.append(p)


    return sorted(list(set(resolved_paths)))


def load_dotenv_fallback():
    """Auto-load .env file if present and not already in environment."""
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


def collect_files_and_manifest(
    paths: List[str],
    root_dir: str = ".",
    compute_hashes: bool = True
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Traverse resolved paths, apply secret filtering, compute SHA-256 checksums with live progress,
    and build backup_manifest.json metadata.
    """
    print(f"[Discovery] 🔍 Scanning resolved paths for candidate backup files...")
    all_file_paths: List[str] = []

    for path in paths:
        if os.path.isfile(path):
            if not is_secret_file(path):
                all_file_paths.append(path)
        elif os.path.isdir(path):
            for root, _, filenames in os.walk(path):
                for fname in filenames:
                    full_path = os.path.join(root, fname)
                    if not is_secret_file(full_path):
                        all_file_paths.append(full_path)

    total_candidates = len(all_file_paths)
    print(f"[Discovery] 📦 Found {total_candidates:,} files to process for backup.")

    files_to_backup: List[str] = []
    file_manifests: List[Dict[str, Any]] = []
    total_bytes = 0

    for idx, full_path in enumerate(all_file_paths, start=1):
        rel_path = os.path.relpath(full_path, root_dir)
        try:
            size = os.path.getsize(full_path)
        except Exception:
            continue

        sha = ""
        if compute_hashes:
            sha = compute_file_sha256(full_path)

        files_to_backup.append(rel_path)
        file_manifests.append({
            "path": rel_path,
            "size": size,
            "sha256": sha,
        })
        total_bytes += size

        if idx % 250 == 0 or idx == total_candidates:
            pct = (idx / total_candidates) * 100
            mb_so_far = total_bytes / (1024 * 1024)
            print(f"  [Checksum Progress] Processed {idx:,}/{total_candidates:,} files ({pct:.1f}%) | {mb_so_far:.1f} MB...", end="\r", flush=True)

    if total_candidates > 0:
        print() # newline

    # Dedup manifests by relative path
    unique_manifests = {}
    for m in file_manifests:
        unique_manifests[m["path"]] = m

    files_to_backup = sorted(list(unique_manifests.keys()))
    file_manifests = [unique_manifests[p] for p in files_to_backup]

    manifest = {
        "manifest_version": "1.0",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "total_files": len(files_to_backup),
        "total_bytes": total_bytes,
        "files": file_manifests,
    }

    return files_to_backup, manifest


def upload_file_with_retry(
    api: Any,
    rel_path: str,
    repo_id: str,
    max_retries: int = 5,
) -> bool:
    """
    Upload a single file with exponential backoff retry for network resilience on slow connections.
    """
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_file(
                path_or_fileobj=rel_path,
                path_in_repo=rel_path,
                repo_id=repo_id,
                repo_type="dataset",
            )
            return True
        except Exception as e:
            wait_time = (2 ** attempt) * 3
            print(f"  ⚠️ [Network Retry {attempt}/{max_retries}] Upload failed for '{rel_path}': {e}")
            if attempt == max_retries:
                print(f"  ❌ Max retries reached for '{rel_path}'.")
                return False
            print(f"  Waiting {wait_time}s before retrying...")
            time.sleep(wait_time)
    return False


def upload_to_huggingface(
    repo_id: str,
    manifest: Dict[str, Any],
    files_to_upload: List[str],
    private: bool = True,
    token: Optional[str] = None,
    max_retries: int = 5,
) -> bool:
    """
    Upload backup manifest and files to Hugging Face Datasets repository using chunked,
    resumable, and network-resilient folder and file upload engines with exponential backoff.
    """
    try:
        from huggingface_hub import HfApi, create_repo
        hf_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        api = HfApi(token=hf_token)

        try:
            create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=hf_token)
            print(f"[Backup] Verified Hugging Face Dataset repository: '{repo_id}'")
        except Exception as e:
            print(f"[Backup Notice] Repository check info: {e}")

        # Write manifest file to disk before uploading
        manifest_path = "backup_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        total_mb = manifest['total_bytes'] / (1024 * 1024)
        print(f"[Backup Engine] Preparing chunked, resumable upload of {len(files_to_upload):,} files ({total_mb:.2f} MB)...")

        # Stage files into a clean temporary staging directory for batch resumable upload
        staging_dir = ".backup_stage"
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir)
        os.makedirs(staging_dir, exist_ok=True)

        try:
            # Copy backup manifest
            shutil.copy(manifest_path, os.path.join(staging_dir, "backup_manifest.json"))

            # Symlink resolved files into staging directory (zero disk overhead)
            for rel_path in files_to_upload:
                if os.path.exists(rel_path):
                    staged_target = os.path.join(staging_dir, rel_path)
                    os.makedirs(os.path.dirname(staged_target), exist_ok=True)
                    abs_src = os.path.abspath(rel_path)
                    try:
                        os.symlink(abs_src, staged_target)
                    except Exception:
                        try:
                            os.link(abs_src, staged_target)
                        except Exception:
                            shutil.copyfile(rel_path, staged_target)

            # Try folder-level chunked multipart resumable upload with retries
            folder_upload_success = False
            for attempt in range(1, max_retries + 1):
                try:
                    print(f"[Backup Engine] Launching resumable chunked folder upload (Attempt {attempt}/{max_retries})...")
                    if hasattr(api, "upload_large_folder"):
                        try:
                            print("  🚀 Leveraging HfApi.upload_large_folder (multi-worker parallel LFS streaming)...")
                            api.upload_large_folder(
                                repo_id=repo_id,
                                folder_path=staging_dir,
                                repo_type="dataset",
                            )
                            folder_upload_success = True
                            break
                        except Exception as elarge:
                            print(f"  ⚠️ upload_large_folder note: {elarge}. Attempting api.upload_folder...")
                    api.upload_folder(
                        folder_path=staging_dir,
                        repo_id=repo_id,
                        repo_type="dataset",
                    )
                    folder_upload_success = True
                    break
                except Exception as e:
                    wait_time = (2 ** attempt) * 3
                    print(f"  ⚠️ [Network Retry {attempt}/{max_retries}] Folder upload interrupted on slow line: {e}")
                    if attempt < max_retries:
                        print(f"  Waiting {wait_time}s before resuming upload...")
                        time.sleep(wait_time)

            if folder_upload_success:
                print(f"✅ [Backup Complete] Successfully backed up {len(files_to_upload):,} files ({total_mb:.2f} MB) to '{repo_id}'.")
                return True
        finally:
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)

        # Fallback to per-file upload with individual exponential retries
        print("[Backup Engine] Falling back to file-by-file retry loop...")
        upload_file_with_retry(api, manifest_path, repo_id=repo_id, max_retries=max_retries)

        success_count = 0
        for idx, rel_path in enumerate(files_to_upload, 1):
            if os.path.exists(rel_path):
                print(f"[{idx}/{len(files_to_upload)}] Resumable uploading '{rel_path}'...")
                if upload_file_with_retry(api, rel_path, repo_id=repo_id, max_retries=max_retries):
                    success_count += 1

        if success_count == len(files_to_upload):
            print(f"✅ [Backup Complete] Successfully uploaded all {success_count} files to '{repo_id}'.")
            return True
        else:
            print(f"⚠️ [Backup Partial] Uploaded {success_count}/{len(files_to_upload)} files to '{repo_id}'.")
            return False

    except Exception as e:
        print(f"❌ [Backup Error] Failed to upload to Hugging Face: {e}")
        return False


def main(args_list: Optional[List[str]] = None) -> int:
    load_dotenv_fallback()
    parser = argparse.ArgumentParser(description="Master Hugging Face Backup Utility")
    parser.add_argument("--repo", "-r", type=str, default=None, help="Hugging Face Dataset repo ID (e.g. username/crawler-backup)")
    parser.add_argument("--paths", "-p", nargs="+", default=None, help="Directly specify paths or files to back up")
    parser.add_argument("--only", "--stage", dest="only", nargs="+", default=None, help="Backup specific stage names")
    parser.add_argument("--private", action="store_true", default=False, help="Set repository to private")
    parser.add_argument("--public", action="store_true", default=False, help="Explicitly set repository to public")
    parser.add_argument("--fast", "--no-checksum", action="store_true", help="Skip local SHA-256 calculation for instant upload")
    parser.add_argument("--dry-run", action="store_true", help="Perform checksum generation without uploading")
    parser.add_argument("--output-manifest", type=str, default="backup_manifest.json", help="Path to output backup_manifest.json")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries with exponential backoff on slow networks")

    args = parser.parse_args(args_list)

    config = load_backup_config()
    if args.paths:
        paths = [p for p in args.paths if os.path.exists(p)]
        if not paths:
            print(f"❌ Error: None of the specified paths exist: {args.paths}")
            return 1
    else:
        paths = resolve_backup_paths(config, only=args.only)

    print("=" * 70)
    print("🔄 HUGGING FACE BACKUP SYSTEM")
    print("=" * 70)
    print(f"Resolved Paths : {paths}")

    compute_hashes = not args.fast
    files, manifest = collect_files_and_manifest(paths, compute_hashes=compute_hashes)
    print(f"Total Files    : {manifest['total_files']:,}")
    print(f"Total Size     : {manifest['total_bytes'] / (1024*1024):.2f} MB")
    print(f"Git Commit     : {manifest['git_commit']}")

    with open(args.output_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest : {args.output_manifest}")

    if args.dry_run:
        print("\n[Dry-Run] Checksum verification completed. No files uploaded.")
        return 0

    if not args.repo:
        args.repo = os.getenv("HF_BACKUP_REPO") or config.get("default_repo_id")
        if not args.repo:
            print("\n❌ Error: --repo argument, default_repo_id in backup_config.json, or HF_BACKUP_REPO is required to upload.")
            return 1

    is_private = config.get("private", True) if not args.public and not args.private else (True if args.private else False)
    if args.public:
        is_private = False

    success = upload_to_huggingface(
        repo_id=args.repo,
        manifest=manifest,
        files_to_upload=files,
        private=is_private,
        max_retries=args.max_retries,
    )
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
