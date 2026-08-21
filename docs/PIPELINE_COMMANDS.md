# 🚀 Full Pipeline Command Reference

Complete step-by-step guide to run the entire data pipeline from raw collection through to final corpus and backup.

---

## Pipeline Overview

```
collect → extract → transform → validate → dedup → select → split → corpus → export / backup
```

---

## Prerequisites

All commands should be run from the project root directory. For large datasets, prefix with memory allocation:

```bash
NODE_OPTIONS="--max-old-space-size=32768"
```

---

## Stage 1: Collect (Raw Data Gathering)

Crawls APIs, websites, and repositories to gather raw data.

```bash
# Stack Overflow — fetches top-voted Q&A threads per tag
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:stack

# Wikipedia (Targeted BFS) — BFS crawls from seed articles
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:wiki

# Wikipedia (Bulk XML Dump) — streams 100M-500M+ tokens of STEM theory on the fly from Wikimedia CDN
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:wiki:dump

# DevDocs — high-throughput offline documentation archives (React, Python, Rust, Tailwind, etc.)
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:devdocs

# Documentation — crawls official docs sites (React, Python, MDN, etc.)
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:doc

# GitHub — automated multi-source repository discovery, ranking & downloading
npm run github:discover
npm run github:append
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:github

# Books — tag-based fast discovery and downloads full-text books & textbooks
npm run books:discover
npm run books:append
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:books

# Reddit — zero-auth open archive streaming for technical & scientific subreddits
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:reddit

# Common Crawl — high-throughput WET stream pre-training engine (500M-2B+ tokens, ideal for RunPod)
npm run collect:cc
# Custom RunPod invocation:
npm run collect:cc -- --concurrency 16 --target-tokens 500000000 --max-files 25
```

**Output:** `output/{source}/*.json` or `output/raw/books/*`

---

## Stage 2: Extract (Parse & Structure)

Parallel workers parse raw data into structured JSONL records.

```bash
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:stack
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:wiki
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:doc
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:github
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:books
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:reddit
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:cp
```

**Output:** `output/extracted/{source}/*.jsonl`

---

## Stage 3: Transform (Build LLM Documents)

Formats extracted records into LLM-ready pretraining/instruction documents with quality metadata.

```bash
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:stack
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:wiki
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:doc
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:github
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:books
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:reddit
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:cp
```

**Output:** `output/transformed/{source}.jsonl`

---

## Stage 4: Validate (Quality Gates)

Runs universal + source-specific validation rules across ALL transformed datasets at once.

```bash
NODE_OPTIONS="--max-old-space-size=32768" npm run validate
```

**Output:**
- `output/validated/{source}/*.jsonl` (clean validated records)
- `output/validated/validation-report.json` (summary report)

---

python3 backup/backup.py --repo your-username/crawler-backup --only corpus checkpoints models --private
```

### Backup everything except raw data and rejected records

```bash
python3 backup/backup.py --repo your-username/crawler-backup --all --exclude raw rejected --private
```

### List available backup stages

```bash
python3 backup/backup.py --repo dummy --list
```

### Auto-backup daemon (runs every 30 minutes)

```bash
nohup python3 backup/auto_backup.py --repo your-username/crawler-backup --interval 30 --private > /tmp/autobackup.log 2>&1 &
```

---

## 📦 High-Performance Sharded Parquet Publishing (Single-Commit)

Converts training JSONL files into compressed, sharded Parquet files (`train-00001.parquet`) with **ZSTD compression** (~75% smaller footprint) and publishes directly to Hugging Face in a **single fast Git commit**.

### 1. Export master corpus to Parquet:
```bash
python3 backup/export_parquet.py
```

### 2. Export & publish directly to Hugging Face:
```bash
python3 backup/export_parquet.py --upload --repo your-username/v2-crawler-parquet --private
```

Detailed reference: [docs/pipeline/PARQUET_EXPORT.md](file:///Users/engmare/personal-projects/crawler/docs/pipeline/PARQUET_EXPORT.md)

### Backup configuration

Edit `backup/backup_config.json` to toggle stages on/off:

```json
{
  "stages": {
    "corpus":    { "enabled": true },
    "raw":       { "enabled": true },
    "training":  { "enabled": false },
    "rejected":  { "enabled": false }
  }
}
```

---

## Full Pipeline (Copy-Paste Ready)

Run the complete pipeline end-to-end:

```bash
# ──────────────────────────────────────
# STAGE 1: COLLECT (RAW DATA)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:stack
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:wiki
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:wiki:dump
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:doc
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:devdocs
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:github
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:books
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:reddit
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:cp
NODE_OPTIONS="--max-old-space-size=32768" npm run collect:cc

# ──────────────────────────────────────
# STAGE 2: EXTRACT (STRUCTURED PARSING)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:stack
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:wiki
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:doc
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:devdocs
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:github
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:books
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:reddit
NODE_OPTIONS="--max-old-space-size=32768" npm run extract:cp

# ──────────────────────────────────────
# STAGE 3: TRANSFORM (LLM DOCUMENTS)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:stack
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:wiki
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:doc
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:devdocs
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:github
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:books
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:reddit
NODE_OPTIONS="--max-old-space-size=32768" npm run transform:cp

# ──────────────────────────────────────
# STAGE 4: VALIDATE (QUALITY GATES)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run validate

# ──────────────────────────────────────
# STAGE 5: DEDUPLICATE (5-STAGE GLOBAL DEDUP)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run dedup -- --resume

# ──────────────────────────────────────
# STAGE 6: SOURCE SELECTION & WHOLE-REPO BALANCING
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run select:corpus

# ──────────────────────────────────────
# STAGE 7: STRATIFIED DATASET SPLITTER (95/3/2)
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run split:dataset

# ──────────────────────────────────────
# STAGE 8: FINAL CORPUS RELEASE BUILDER
# ──────────────────────────────────────
NODE_OPTIONS="--max-old-space-size=32768" npm run build:corpus

# ──────────────────────────────────────
# STAGE 9: PARQUET EXPORT & HUGGING FACE PUBLISH
# ──────────────────────────────────────
python3 backup/export_parquet.py --dataset-dir output/final --repo-id enigmare/v2-crawler --upload

# ──────────────────────────────────────
# STAGE 10: BACKUP PIPELINE ARTIFACTS
# ──────────────────────────────────────
python3 backup/backup.py --repo enigmare/v2-crawler-pipeline-backup --private
```

---

## Part 2: Custom GPT Model Training (4 Steps)

Detailed reference: [docs/trainer/TRAINING_GUIDE.md](file:///Users/engmare/personal-projects/crawler/llm/trainer/TRAINING_GUIDE.md)

```
train.jsonl → 1. train_tokenizer.py → 2. encode_corpus.py → 3. train.py → 4. generate.py
```

### Step 1: Train BPE Tokenizer

Trains subword BPE vocabulary and merge rules from the merged corpus:

```bash
PYTHONPATH=. python3 train_tokenizer.py \
    --input output/datasets/txt/train.txt \
    --vocab-size 32000 \
    --output models/tokenizer \
    --verbose \
    --stats
```

**Output:** `models/tokenizer/` (`tokenizer.json`, `vocab.json`, `merges.txt`)

### Step 2: Encode Corpus to Binary

Converts pre-split dataset text files (`train.txt`, `validation.txt`, `test.txt`) into zero-copy binary token streams (`train.bin`, `validation.bin`, `test.bin`):

```bash
PYTHONPATH=. python3 encode_corpus.py \
    --corpus output/datasets/txt \
    --tokenizer models/tokenizer \
    --output data \
    --verbose \
    --stats
```

> [!NOTE]
> - **Dataset location**: `--corpus` accepts either a directory path (e.g. `--corpus output/datasets/txt`) or a specific file (e.g. `--corpus output/datasets/txt/train.txt`). If `--corpus` is omitted, `encode_corpus.py` automatically defaults to `output/datasets/txt/`.
> - **No re-splitting**: `encode_corpus.py` automatically detects pre-split files (`train.txt`, `validation.txt`, `test.txt`) inside the specified folder or alongside `train.txt` and encodes each split directly without re-splitting. The `--train-split` parameter is not needed for pre-split datasets.

**Output:** `data/train.bin`, `data/validation.bin`, `data/test.bin`, `data/metadata.json`

### Step 3: Train Custom GPT Model

Trains autoregressive language model on the binary token stream:

```bash
# Local testing on Mac (Tiny preset)
PYTHONPATH=. python3 train.py --preset tiny --dataset-dir data --checkpoint-dir checkpoints --epochs 3 --batch-size 4 --context-length 512

# GPU / CUDA Training (Small preset ~124M params)
PYTHONPATH=. python3 train.py --preset small --dataset-dir data --checkpoint-dir checkpoints --epochs 5 --batch-size 16 --context-length 1024 --gradient-accumulation-steps 4 --learning-rate 3e-4
```

> [!TIP]
> **Persistent Cloud Training (`tmux` / `nohup`)**:
> Closing a cloud terminal tab (RunPod) terminates foreground processes. Run training inside `tmux` or `nohup` so it continues uninterrupted:
> ```bash
> # Option 1: tmux (Recommended)
> tmux new -s train
> PYTHONPATH=. python3 train.py --preset medium --dataset-dir data/v1 --checkpoint-dir checkpoints --epochs 5 --batch-size 4 --gradient-accumulation-steps 8
> # Detach with Ctrl+B then D. Re-attach later with: tmux attach -t train
>
> # Option 2: nohup
> PYTHONPATH=. nohup python3 train.py --preset medium --dataset-dir data/v1 --checkpoint-dir checkpoints --epochs 5 --batch-size 4 --gradient-accumulation-steps 8 > training.log 2>&1 &
> tail -f training.log
> ```

> [!IMPORTANT]
> **Resuming Training from a Checkpoint**:
> If training stops or is interrupted, resume seamlessly from any saved step checkpoint without losing optimizer or learning rate state:
> ```bash
> PYTHONPATH=. python3 train.py \
>     --preset medium \
>     --dataset-dir data/v1 \
>     --checkpoint-dir checkpoints \
>     --epochs 5 \
>     --batch-size 4 \
>     --gradient-accumulation-steps 8 \
>     --resume-checkpoint checkpoints/v1/checkpoint_medium_step_15000.pt
> ```

**Output:** `checkpoints/v1/best_checkpoint_small.pt`, `checkpoints/v1/checkpoint_medium_step_15000.pt`, `checkpoints/v1/model_manifest.json`

### Step 4: Post-Training Test Set Benchmark Evaluation

Evaluates trained checkpoint on `data/test.bin` and updates `checkpoints/v1/model_manifest.json`:

```bash
PYTHONPATH=. python3 evaluate.py \
    --checkpoint checkpoints/v1/best_checkpoint_small.pt \
    --tokenizer models/tokenizer \
    --split test
```

**Output:** Loss, Perplexity, `output/test_evaluation_report.json`, and updated `checkpoints/v1/model_manifest.json`

### Step 5: Inspect Model Architecture & Manifest

Inspects checkpoint parameter counts, layer details, dataset hashes, and manifest summary:

```bash
# Auto-discovers latest/best checkpoint
PYTHONPATH=. python3 inspect_model.py

# Or inspect specific checkpoint
PYTHONPATH=. python3 inspect_model.py --checkpoint checkpoints/v1/best_checkpoint_small.pt
```

### Step 6: Automated Benchmark Evaluation Suite & Comparison

Runs automated prompt benchmarks, collects token diagnostics, and compares checkpoints side-by-side:

```bash
# 1. Run automated evaluation suite over prompts.json
PYTHONPATH=. python3 evaluate_model.py \
    --checkpoint checkpoints/v1/checkpoint_medium_step_11000.pt \
    --tokenizer models/v1/tokenizer \
    --prompts evaluation-config/prompts.json \
    --output evaluations/v1

# 2. Compare step evaluations side-by-side
PYTHONPATH=. python3 compare_evaluations.py \
    evaluations/v1/step_4000 \
    evaluations/v1/step_11000
```

**Output:** Self-contained step directory `evaluations/v1/step_11000/` containing `metadata.json`, `statistics.json`, `result.json`, `tokens.json`, and registry `manifest.json`. See [EVALUATION_GUIDE.md](file:///Users/engmare/personal-projects/crawler/docs/EVALUATION_GUIDE.md) for complete details.

### Step 7: Text Generation & Interactive REPL

Runs interactive terminal chat REPL or single prompt inference:

```bash
# Interactive REPL mode
PYTHONPATH=. python3 generate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer

# Single prompt execution
PYTHONPATH=. python3 generate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer --prompt "Write a TypeScript function to stream JSONL:" --max-new-tokens 100
```



---

## Clean & Re-run (Per Source)

To re-run a specific source from scratch:

```bash
# Clean and re-run Stack Overflow
rm -rf output/extracted/stackoverflow/* output/transformed/stackoverflow/*
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:stack
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:stack

# Clean and re-run Wikipedia
rm -rf output/extracted/wikipedia/* output/transformed/wikipedia/*
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:wiki
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:wiki

# Clean and re-run Documentation
rm -rf output/extracted/documentation/* output/transformed/documentation/*
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:doc
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:doc

# Clean and re-run GitHub
rm -rf output/extracted/github/* output/transformed/github/*
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:github
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:github
```

---

## Output Directory Structure

```
output/
├── stackoverflow/          # Stage 1: Raw collected data
├── wikipedia/
├── documentation/
├── github/
├── extracted/              # Stage 2: Structured JSONL records
│   ├── stackoverflow/      #   └── javascript.jsonl, python.jsonl, ...
│   ├── wikipedia/          #   └── computer_science.jsonl, docker.jsonl, ...
│   ├── documentation/      #   └── react_dev.jsonl, python_org.jsonl, ...
│   └── github/             #   └── facebook_react.jsonl, vercel_next_js.jsonl, ...
├── transformed/            # Stage 3: LLM-ready instruction documents
│   ├── stackoverflow/
│   ├── wikipedia/
│   ├── documentation/
│   └── github/
├── validated/              # Stage 4: Quality-gated records
│   ├── stackoverflow/
│   ├── wikipedia/
│   ├── documentation/
│   ├── github/
│   └── validation-report.json
├── deduped/                # Stage 5: Deduplicated records
├── corpus/                 # Stage 6-7: Final merged + split datasets
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
└── rejected/               # Quality-rejected records (for debugging)
```
