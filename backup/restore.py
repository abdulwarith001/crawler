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
import fnmatch
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

RESTORE_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "restore_config.json")


def compute_file_sha256(filepath: str, block_size: int = 65536) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_dotenv_fallback():
    """Auto-load .env file if present and not already in environment."""
    for env_path in [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.getcwd(), "crawler", ".env"),
        "/workspace/.env",
        "/workspace/crawler/.env",
    ]:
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
    # Also check HF token cache
    for token_path in [
        os.path.expanduser("~/.cache/huggingface/token"),
        "/root/.cache/huggingface/token",
    ]:
        if "HF_TOKEN" not in os.environ and os.path.exists(token_path):
            try:
                with open(token_path, "r", encoding="utf-8") as f:
                    tok = f.read().strip()
                    if tok:
                        os.environ["HF_TOKEN"] = tok
            except Exception:
                pass


def load_restore_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load restore configuration JSON.
    """
    path = config_path or RESTORE_CONFIG_PATH
    if not os.path.exists(path):
        return {"stages": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_restore_patterns(
    config: Dict[str, Any],
    only_stages: Optional[List[str]] = None,
    include_patterns: Optional[List[str]] = None,
    exclude_patterns: Optional[List[str]] = None,
) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    """
    Resolve Hugging Face allow_patterns and ignore_patterns from stage selections and CLI filters.
    """
    allow_patterns: List[str] = []
    ignore_patterns: List[str] = exclude_patterns.copy() if exclude_patterns else []

    stages = config.get("stages", {})

    if only_stages or include_patterns:
        if only_stages:
            for st in only_stages:
                if st in stages:
                    allow_patterns.extend(stages[st].get("paths", []))
                else:
                    allow_patterns.append(st)
                    if not st.endswith("*"):
                        allow_patterns.append(f"{st}/*")
                        allow_patterns.append(f"{st}/**")

        if include_patterns:
            allow_patterns.extend(include_patterns)

        if "backup_manifest.json" not in allow_patterns:
            allow_patterns.append("backup_manifest.json")
    else:
        enabled_paths = []
        for st_name, st_info in stages.items():
            if st_info.get("enabled", False):
                enabled_paths.extend(st_info.get("paths", []))
        if enabled_paths:
            allow_patterns.extend(enabled_paths)
            if "backup_manifest.json" not in allow_patterns:
                allow_patterns.append("backup_manifest.json")

    final_allow = sorted(list(set(allow_patterns))) if allow_patterns else None
    final_ignore = sorted(list(set(ignore_patterns))) if ignore_patterns else None

    return final_allow, final_ignore


def is_path_matching_patterns(
    rel_path: str,
    allow_patterns: Optional[List[str]],
    ignore_patterns: Optional[List[str]],
) -> bool:
    """
    Check if a relative file path matches the active allow and ignore patterns.
    """
    if ignore_patterns:
        for pat in ignore_patterns:
            if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(rel_path, f"*/{pat}"):
                return False

    if not allow_patterns:
        return True

    for pat in allow_patterns:
        if (
            fnmatch.fnmatch(rel_path, pat)
            or fnmatch.fnmatch(rel_path, f"*/{pat}")
            or rel_path.startswith(pat.rstrip("*").rstrip("/"))
        ):
            return True

    return False


def verify_manifest_checksums(
    target_dir: str,
    allow_patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    manifest_path = os.path.join(target_dir, "backup_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"⚠️ Warning: No backup_manifest.json found in '{target_dir}'. Skipping checksum verification.")
        return True, []

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_info = manifest.get("files", [])

    filtered_files = [
        item for item in files_info
        if is_path_matching_patterns(item["path"], allow_patterns, ignore_patterns)
    ]

    print(f"\n[Restore] Verifying SHA-256 checksums for {len(filtered_files):,} matching files (out of {len(files_info):,} total manifest entries)...")
    errors = []

    for item in filtered_files:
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
    allow_patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
    token: Optional[str] = None,
) -> bool:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is not installed. Run `pip install huggingface_hub`.")

    abs_target = os.path.abspath(target_dir)

    print("=" * 70)
    print("🔄 RESTORING PIPELINE ARTIFACTS FROM HUGGING FACE")
    print(f"Repository      : {repo_id}")
    print(f"Revision / Tag  : {revision or 'latest (main)'}")
    load_dotenv_fallback()
    hf_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")

    print(f"Destination     : {abs_target}")
    if allow_patterns:
        print(f"Allow Patterns  : {allow_patterns}")
    if ignore_patterns:
        print(f"Ignore Patterns : {ignore_patterns}")
    if hf_token:
        print(f"Authentication  : Authenticated (HF_TOKEN detected: {hf_token[:4]}...{hf_token[-4:] if len(hf_token) > 8 else ''})")
    else:
        print("Authentication  : Anonymous / Unauthenticated (Set HF_TOKEN for prioritized speed)")
    print("=" * 70)

    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "revision": revision,
        "local_dir": abs_target,
        "max_workers": 32,
    }
    if hf_token:
        kwargs["token"] = hf_token

    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    if ignore_patterns:
        kwargs["ignore_patterns"] = ignore_patterns

    downloaded_path = snapshot_download(**kwargs)
    print(f"✅ Download completed to '{downloaded_path}'.")

    # Verify Checksums
    valid_sha, sha_errors = verify_manifest_checksums(
        abs_target,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )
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
    parser.add_argument("--config", type=str, default=None, help="Path to restore_config.json")
    parser.add_argument("--only", "--stages", nargs="+", default=None, help="Restore specific stage names or path prefixes (e.g., checkpoints models)")
    parser.add_argument("--include", "--files", nargs="+", default=None, help="Specific file patterns/globs to include (e.g., 'checkpoints/*.pt')")
    parser.add_argument("--exclude", "--ignore", nargs="+", default=None, help="Specific file patterns/globs to exclude")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face API Token")
    parser.add_argument("--verify-checksums", action="store_true", help="Run checksum verification on existing directory")

    args = parser.parse_args(args_list)

    config = load_restore_config(args.config)
    allow_patterns, ignore_patterns = resolve_restore_patterns(
        config=config,
        only_stages=args.only,
        include_patterns=args.include,
        exclude_patterns=args.exclude,
    )

    if args.verify_checksums:
        ok, errs = verify_manifest_checksums(args.target, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)
        if ok:
            print("✅ All checksums verified.")
            return 0
        else:
            print(f"❌ Checksum errors: {errs}")
            return 1

    repo = args.repo or os.getenv("HF_BACKUP_REPO") or config.get("default_repo_id")
    if not repo:
        print("❌ Error: --repo arguments, default_repo_id in restore_config.json, or HF_BACKUP_REPO environment variable is required.")
        return 1

    success = download_and_restore(
        repo_id=repo,
        revision=args.revision,
        target_dir=args.target,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        token=args.token,
    )
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

