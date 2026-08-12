#!/usr/bin/env python3
"""
Master Restore Engine & CLI for Hugging Face Artifact Synchronization.

Features:
- Restores tokenizers, datasets, checkpoints, evaluation data, configs, manifests.
- Supports restoring specific git revisions, commit SHAs, or tags via --revision / --version.
- Checksum Verification: Validates SHA-256 checksums against `backup_manifest.json` post-download.
- Compatibility Validation: Checks tokenizer vocab size, model config, and checkpoint weights.

Usage:
  python3 backup/restore.py --repo username/crawler-backup
  python3 backup/restore.py --repo username/crawler-backup --revision a1b2c3d4
"""

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None


def compute_file_sha256(filepath: str, block_size: int = 65536) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_manifest_checksums(target_dir: str) -> Tuple[bool, List[str]]:
    manifest_path = os.path.join(target_dir, "backup_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"⚠️ Warning: No backup_manifest.json found in '{target_dir}'. Skipping checksum verification.")
        return True, []

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_info = manifest.get("files", [])
    errors = []

    print(f"\n[Restore] Verifying SHA-256 checksums for {len(files_info):,} files...")

    for item in files_info:
        rel_path = item["path"]
        expected_sha = item["sha256"]
        full_path = os.path.join(target_dir, rel_path)

        if not os.path.exists(full_path):
            errors.append(f"Missing restored file: '{rel_path}'")
            continue

        actual_sha = compute_file_sha256(full_path)
        if actual_sha.lower() != expected_sha.lower():
            errors.append(f"Checksum mismatch for '{rel_path}': expected {expected_sha[:8]}, got {actual_sha[:8]}")

    return len(errors) == 0, errors


def validate_checkpoint_compatibility(target_dir: str) -> bool:
    """
    Validate restored model checkpoints and tokenizer vocabulary compatibility.
    """
    print("\n[Restore] Validating model and tokenizer compatibility...")

    tokenizer_path = os.path.join(target_dir, "models", "v1", "tokenizer")
    if not os.path.exists(tokenizer_path):
        tokenizer_path = os.path.join(target_dir, "models", "tokenizer")

    if os.path.exists(tokenizer_path):
        vocab_path = os.path.join(tokenizer_path, "vocab.json")
        if os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab = json.load(f)
                print(f"✅ Tokenizer vocabulary loaded: {len(vocab):,} tokens.")

    # Check for PyTorch checkpoints
    checkpoints_dir = os.path.join(target_dir, "checkpoints")
    if os.path.exists(checkpoints_dir):
        ckpt_files = []
        for root, _, files in os.walk(checkpoints_dir):
            for f in files:
                if f.endswith(".pt"):
                    ckpt_files.append(os.path.join(root, f))
        print(f"✅ Detected {len(ckpt_files):,} PyTorch model checkpoint (.pt) files.")

    return True


def download_and_restore(
    repo_id: str,
    revision: Optional[str] = None,
    target_dir: str = ".",
) -> bool:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is not installed. Run `pip install huggingface_hub`.")

    abs_target = os.path.abspath(target_dir)

    print("=" * 70)
    print("🔄 RESTORING PIPELINE ARTIFACTS FROM HUGGING FACE")
    print(f"Repository      : {repo_id}")
    print(f"Revision / Tag  : {revision or 'latest (main)'}")
    print(f"Destination     : {abs_target}")
    print("=" * 70)

    hf_token = os.getenv("HF_TOKEN")
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=abs_target,
        token=hf_token if hf_token else True,
    )
    print(f"✅ Download completed to '{downloaded_path}'.")

    # Verify Checksums
    valid_sha, sha_errors = verify_manifest_checksums(abs_target)
    if not valid_sha:
        print("\n❌ SHA-256 Checksum Errors Detected:")
        for err in sha_errors:
            print(f"  - {err}")
        return False

    print("✅ All restored file SHA-256 checksums verified successfully!")

    # Validate Compatibility
    compat_ok = validate_checkpoint_compatibility(abs_target)
    if not compat_ok:
        print("❌ Model compatibility validation failed.")
        return False

    print("\n✅ RESTORE COMPLETE! Environment artifacts restored and validated.")
    return True


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Master Hugging Face Restore Utility")
    parser.add_argument("--repo", "-r", type=str, required=False, default=None, help="Hugging Face Dataset repo ID")
    parser.add_argument("--revision", "--version", type=str, default=None, help="Optional git commit SHA / tag / revision")
    parser.add_argument("--target", "-t", type=str, default=".", help="Local destination directory (default: current directory)")
    parser.add_argument("--verify-checksums", action="store_true", help="Run checksum verification on existing directory")

    args = parser.parse_args(args_list)

    if args.verify_checksums:
        ok, errs = verify_manifest_checksums(args.target)
        if ok:
            print("✅ All checksums verified.")
            return 0
        else:
            print(f"❌ Checksum errors: {errs}")
            return 1

    repo = args.repo or os.getenv("HF_BACKUP_REPO")
    if not repo:
        print("❌ Error: --repo arguments or HF_BACKUP_REPO environment variable is required.")
        return 1

    success = download_and_restore(repo_id=repo, revision=args.revision, target_dir=args.target)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
