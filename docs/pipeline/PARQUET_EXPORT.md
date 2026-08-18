# 📦 Sharded Parquet Exporter & Single-Commit Publisher Guide

The **Sharded Parquet Exporter** ([`backup/export_parquet.py`](file:///Users/engmare/personal-projects/crawler/backup/export_parquet.py)) converts massive JSONL training corpora into compressed, production-grade Apache Parquet shards optimized for **Hugging Face Datasets** streaming.

---

## 🌟 Key Features

1. **~70–80% Storage & Upload Savings:**
   - Uses **Zstandard (`zstd`) level 3 compression** natively.
   - Converts 120 GB of raw JSONL into ~30–35 GB of Parquet shards.
2. **Single-Commit Hugging Face Publishing:**
   - Bypasses multi-commit churn and rate limits by publishing 20–30 clean `.parquet` shards in **one single Git commit**.
3. **Native Hugging Face Dataset Viewer & Streaming:**
   - Automatically generates a standardized `README.md` dataset card with schema mappings.
   - Compatible with zero-copy Python streaming:
     ```python
     from datasets import load_dataset
     dataset = load_dataset("your-username/v2-crawler-parquet", split="train", streaming=True)
     ```
4. **Standardized Schema:**
   - `id` (`string`): Unique document identifier.
   - `source` (`string`): Plugin/source name (`github`, `devdocs`, `wikipedia_dump`, `books`, etc.).
   - `title` (`string`): Document/file title.
   - `language` (`string`): Programming language or subject.
   - `text` (`string`): Full pretraining code/prose content.
   - `tokens` (`int64`): Exact token count.
   - `metadata` (`string`): JSON string of repository, license, and provenance metadata.

---

## 🚀 CLI Commands

### 1. Basic Export from Master Corpus:
```bash
# Exports output/corpus/corpus.jsonl to output/parquet/ (50,000 docs per shard):
python3 backup/export_parquet.py
```

### 2. Custom Shard Size and Input Source:
```bash
# Export from deduplicated JSONL with 100,000 documents per shard:
python3 backup/export_parquet.py \
  --input output/deduplicated/deduplicated.jsonl \
  --output-dir output/parquet \
  --shard-size 100000 \
  --compression zstd
```

### 3. Export AND Upload Directly to Hugging Face:
```bash
# Uploads all generated Parquet shards to your private Hugging Face dataset in a single commit:
python3 backup/export_parquet.py \
  --upload \
  --repo your-username/v2-crawler-parquet \
  --private
```

---

## ⚙️ Command-Line Arguments Reference

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input`, `-i` | `string` | Auto-detects (`corpus.jsonl` $\to$ `deduplicated.jsonl` $\to$ `transformed/`) | Input JSONL file or directory |
| `--output-dir`, `-o` | `string` | `output/parquet` | Output directory for Parquet shards |
| `--shard-size`, `-s` | `int` | `50000` | Number of documents per Parquet shard |
| `--compression`, `-c` | `string` | `zstd` | Compression algorithm (`zstd`, `snappy`, `gzip`, `none`) |
| `--upload` | `flag` | `false` | Automatically uploads to Hugging Face |
| `--repo`, `-r` | `string` | `None` | Hugging Face Dataset repository ID (e.g. `username/dataset-name`) |
| `--private` | `flag` | `false` | Set target Hugging Face repository to Private |
| `--public` | `flag` | `false` | Explicitly set target Hugging Face repository to Public |
