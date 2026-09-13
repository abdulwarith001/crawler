"""
Unit tests for Backup and Restore Systems, Secret Filtering, and Checksum Validation.
"""

import json
import os
import tempfile
from backup.backup import collect_files_and_manifest, is_secret_file
from backup.restore import verify_manifest_checksums


def test_secret_filtering():
    assert is_secret_file(".env") is True
    assert is_secret_file(".env.local") is True
    assert is_secret_file("id_rsa") is True
    assert is_secret_file("server.pem") is True
    assert is_secret_file("api_token.txt") is True
    assert is_secret_file("secret_key.json") is True

    # Normal files must not be filtered out
    assert is_secret_file("model.pt") is False
    assert is_secret_file("train.bin") is False
    assert is_secret_file("train.yaml") is False
    assert is_secret_file("sft_prepared.jsonl") is False


def test_collect_files_and_checksum_manifest():
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create dummy normal file and dummy secret file
        normal_file = os.path.join(tmp_dir, "normal.txt")
        secret_file = os.path.join(tmp_dir, ".env")

        with open(normal_file, "w") as f:
            f.write("hello world reproducibility")
        with open(secret_file, "w") as f:
            f.write("SECRET_KEY=12345")

        files, manifest = collect_files_and_manifest([normal_file, secret_file], root_dir=tmp_dir)

        # Secret file must be excluded
        assert "normal.txt" in files
        assert ".env" not in files

        assert manifest["total_files"] == 1
        assert len(manifest["files"]) == 1
        assert manifest["files"][0]["path"] == "normal.txt"
        assert "sha256" in manifest["files"][0]


def test_restore_checksum_verification():
    with tempfile.TemporaryDirectory() as tmp_dir:
        sample_file = os.path.join(tmp_dir, "data.txt")
        with open(sample_file, "w") as f:
            f.write("test content")

        files, manifest = collect_files_and_manifest([sample_file], root_dir=tmp_dir)
        manifest_path = os.path.join(tmp_dir, "backup_manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        # Valid verification
        valid, errors = verify_manifest_checksums(tmp_dir)
        assert valid is True
        assert len(errors) == 0

        # Tamper with file content
        with open(sample_file, "w") as f:
            f.write("tampered content")

        valid_after, errors_after = verify_manifest_checksums(tmp_dir)
        assert valid_after is False
        assert len(errors_after) > 0
