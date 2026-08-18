# Stage 8: Backup, Restoration & Parquet Publishing Specification

The **Backup & Synchronization Engine** is Stage 8 of the AI data pipeline. It orchestrates reliable, multi-part, resumable synchronization of raw datasets, extracted records, transformed JSONL corpora, tokenizers, checkpoints, and Parquet releases to Hugging Face Hub.

---

## 1. 🛡️ Master Backup Module (`backup/backup.py`)

Performs chunked, resumable multipart synchronization of pipeline data and model checkpoints to Hugging Face Datasets.

### Command Usage:
```bash
# Standard backup (syncs enabled stages in backup_config.json to Hugging Face):
python3 backup/backup.py --repo username/v2-crawler --private

# Fast backup (skips client-side SHA-256 pre-pass for multi-gigabyte uploads):
python3 backup/backup.py --repo username/v2-crawler --fast --public

# Backup only specific stages:
python3 backup/backup.py --repo username/v2-crawler --only corpus models checkpoints --private

# Dry run (inspect manifest and file list without uploading):
python3 backup/backup.py --repo username/v2-crawler --dry-run
```

### Key Features & Safety Rules:
* 🔒 **Strict Secret Filtering**: Automatically excludes `.env`, `*token*`, `*key*`, `*secret*`, `*.pem`, `*rsa*`, and `.git/`.
* 🛡️ **Zero Data Corruption**: Verifies SHA-256 checksums and writes `backup_manifest.json`.
* 🔄 **Exponential Backoff**: Recovers automatically from network dropouts and timeouts across 5 retry attempts.
* ⚡ **Fast Mode (`--fast` / `--no-checksum`)**: Bypasses local SHA-256 calculation for instant multi-gigabyte uploads.

---

## 2. 📦 High-Performance Sharded Parquet Exporter (`backup/export_parquet.py`)

Converts massive JSONL datasets into compressed, sharded Apache Parquet files (`train-00001.parquet`) with **ZSTD compression** (~75% smaller footprint) and publishes to Hugging Face in a **single Git commit**.

### Command Usage:
```bash
# Export master corpus to sharded Parquet files in output/parquet/:
python3 backup/export_parquet.py

# Export custom input file with custom shard size:
python3 backup/export_parquet.py \
  --input output/deduplicated/deduplicated.jsonl \
  --output-dir output/parquet \
  --shard-size 50000 \
  --compression zstd

# Export and upload to Hugging Face in 1 single clean commit:
python3 backup/export_parquet.py \
  --upload \
  --repo username/v2-crawler-parquet \
  --private
```

### Key Parquet Features:
* 🗜️ **Zstandard (`zstd`) Level 3 Compression**: Shrinks 120 GB raw JSONL down to ~30–35 GB.
* 🚀 **Single Commit Publishing**: Zero commit churn or HTTP 429 rate limit handshakes.
* 🌐 **Hugging Face Dataset Viewer & Streaming**: Generates `README.md` dataset card for instant Python streaming:
  ```python
  from datasets import load_dataset
  dataset = load_dataset("username/v2-crawler-parquet", split="train", streaming=True)
  ```

---

## 3. 🔄 Dataset & Checkpoint Restore Engine (`backup/restore.py`)

Downloads and reconstructs datasets, tokenizers, configs, and model checkpoints from a Hugging Face backup repository.

### Command Usage:
```bash
# Restore all enabled stages from Hugging Face:
python3 backup/restore.py --repo username/v2-crawler

# Restore only corpus and models:
python3 backup/restore.py --repo username/v2-crawler --only corpus models

# Force overwrite of existing local files:
python3 backup/restore.py --repo username/v2-crawler --force
```

### Key Features:
* 📥 **Checksum Verification**: Validates downloaded file integrity against remote `backup_manifest.json`.
* 🛡️ **Safe Staging**: Downloads to staging directories before atomically linking into `output/`.

---

## 4. ⏰ Auto-Backup Daemon (`backup/auto_backup.py`)

Background daemon that automatically triggers backup synchronization on a recurring interval.

### Command Usage:
```bash
# Launch background daemon running every 30 minutes:
nohup python3 backup/auto_backup.py --repo username/v2-crawler --interval 30 --private > /tmp/autobackup.log 2>&1 &
```

---

## 5. ⚙️ Configuration Reference (`backup/backup_config.json`)

Controls which directories and stages are included in standard backups:

```json
{
  "stages": {
    "corpus": {
      "enabled": true,
      "paths": ["output/corpus", "output/datasets", "output/transformed"]
    },
    "raw": {
      "enabled": true,
      "paths": ["output/raw", "output/extracted"]
    },
    "configs": {
      "enabled": true,
      "paths": ["config"]
    },
    "training": {
      "enabled": true,
      "paths": ["models", "checkpoints", "data"]
    },
    "rejected": {
      "enabled": false,
      "paths": ["output/rejected"]
    }
  }
}
```
