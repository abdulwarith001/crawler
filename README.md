# Generic Web Crawler & Custom GPT Training Engine

A production-grade, generic web crawler, text extractor, transformer, corpus builder, and custom **Decoder-Only GPT Language Model** training framework built from scratch in TypeScript and PyTorch.

---

## Features

- **Multi-Source Data Crawling**: Dedicated collectors for GitHub, StackOverflow, Documentation sites, and Wikipedia.
- **Text Processing & Deduplication**: High-speed SimHash/MinHash deduplication, section classifiers, QA classifiers, and corpus builders.
- **Custom BPE Tokenizer**: Built-in Byte-Pair Encoding tokenizer with vocabulary generation and binary stream serialization (`train.bin`, `validation.bin`, `test.bin`).
- **Decoder-Only GPT Model**: PyTorch GPT-2/GPT-3 style Transformer supporting Rotary Position Embeddings (RoPE), LayerNorm, FlashAttention, and Weight Tying.
- **Versioned Checkpoints**: Every training run produces an isolated output directory (`checkpoints/v1/`, `checkpoints/v2/`, etc.) containing state checkpoints and a self-contained `model_manifest.json`.
- **Model Inspector CLI**: Auto-discovers and inspects checkpoints, printing detailed parameter counts and architecture reports.
- **Remote Hugging Face Backup**: Atomic, chunked HF dataset uploader for syncing datasets and model checkpoints without timeouts.

---

## 🚀 Quick Start Guide

### Step 1: Clone Repository & Install Node.js Dependencies

Prerequisites: **Node.js 20+** and **Python 3.10+**.

#### If Node.js / npm is not installed on Linux:
```bash
# Ubuntu/Debian: Install Node.js 20 LTS via NodeSource
apt-get update && apt-get install -y curl
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs
```

#### Clone & Install Dependencies:
```bash
# Clone the repository
git clone <your-repo-url>
cd crawler

# Install TypeScript/Node.js dependencies
npm install
```

### Step 2: Python Virtual Environment & Dependencies

```bash
# 1. Create virtual environment
python3 -m venv .venv

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Upgrade pip
pip install --upgrade pip

# 4. Install PyTorch:
# For GPU (CUDA 12.1 Server - Recommended for training):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# For CPU / Mac:
pip install torch

# 5. Install remaining Python packages
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` in the project root:

```bash
cp .env.example .env
```

Edit `.env` to add your API credentials:

```env
# GitHub Personal Access Token (increases API rate limit from 60 to 5,000 req/hr)
GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Stack Exchange API Key (increases daily quota from 300 to 10,000 req/day)
STACK_EXCHANGE_KEY=xxxxxxxxxxxxxxxxxxxxxxxxx

# Hugging Face Access Token (used by backup/backup.py for remote dataset/model sync)
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

---

## 🔑 Environment Variables Reference

| Variable | Description | Where Used | Mandatory? |
|:---|:---|:---|:---|
| `GITHUB_TOKEN` | GitHub Personal Access Token (PAT). Increases API rate limits from 60 to 5,000 requests/hour. | `npm run collect:github` | Recommended for GitHub crawling |
| `STACK_EXCHANGE_KEY` | Stack Exchange API key. Increases daily quota from 300 to 10,000 requests/day. | `npm run collect:stack` | Recommended for Stack Overflow crawling |
| `HF_TOKEN` | Hugging Face user access token with write permissions for dataset backup. | `python3 backup/backup.py` | Optional (required for HF backup) |
| `NODE_OPTIONS` | Heap memory allocation parameter (e.g. `NODE_OPTIONS="--max-old-space-size=40960"`). | All TypeScript CLI scripts | Recommended for large datasets |

---

## 🛠️ Complete Pipeline Workflow

> **Note on Heap Memory**: For large datasets, prefix Node.js commands with `NODE_OPTIONS="--max-old-space-size=40960"` (40GB heap) to prevent JavaScript out-of-memory errors.

### 1. Data Crawling & Harvesting (TypeScript)

```bash
# 9 Multi-Source Pretraining Harvest Collectors:
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:github
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:stack
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:wiki:dump
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:devdocs
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:books
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:reddit
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:cp
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:cc
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:doc
```

### 2. Extract & Transform Data

```bash
# Extract structured content from raw formats:
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:github
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:stack
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:wiki
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:devdocs
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:books
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:reddit
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:cp
NODE_OPTIONS="--max-old-space-size=40960" npm run extract:doc

# Transform into standardized pretraining JSONL:
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:github
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:stack
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:wiki
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:devdocs
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:books
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:reddit
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:cp
NODE_OPTIONS="--max-old-space-size=40960" npm run transform:doc
```

### 3. Modular 5-Stage Dataset Finalization Pipeline

```bash
# Stage 1: Universal Quality & Schema Validation -> output/validated/
NODE_OPTIONS="--max-old-space-size=40960" npm run validate

# Stage 2: Global Cross-Source Deduplication (Exact + SimHash/MinHash) -> output/deduplicated/
NODE_OPTIONS="--max-old-space-size=40960" npm run dedup

# Stage 3: Soft-Budget Source & Language Selection -> output/selected/
NODE_OPTIONS="--max-old-space-size=40960" npm run select:corpus

# Stage 4: Stratified 95/3/2 Dataset Split -> output/split/{train,validation,test}/
NODE_OPTIONS="--max-old-space-size=40960" npm run split:dataset

# Stage 5: Final Master Corpus Assembly -> output/final/{train,validation,test}.{jsonl,txt}
NODE_OPTIONS="--max-old-space-size=40960" npm run build:corpus

# Stage 6: Export ZSTD Parquet & Upload to Hugging Face
python3 backup/export_parquet.py --dataset-dir output/final --repo-id your-hf-repo --upload
```

---

## 🧹 Cleaning & Resetting Data (Start Fresh)

If you made a mistake or want to delete raw output folders and resume checkpoints to start a collection from scratch:

### Option 1: Delete Folders Manually (Per Source)

```bash
# Clean Documentation raw data & cache
rm -rf output/raw/documentation .cache/documentation

# Clean Stack Overflow raw data & cache
rm -rf output/raw/stackoverflow .cache/stackoverflow

# Clean GitHub raw data & cache
rm -rf output/raw/github .cache/github

# Clean Wikipedia raw data & cache
rm -rf output/raw/wikipedia .cache/wikipedia

# Clean ALL raw collected data, caches, and extracted outputs at once:
rm -rf output/raw/* output/extracted/* output/transformed/* .cache/*
```

### Option 2: Use `--fresh` Flag (Automatic Cache Bypass)

You can pass `--fresh` to any collector script to ignore existing cache checkpoints and force a fresh crawl:

```bash
# Force fresh collection without manual folder deletion
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:doc -- --fresh
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:stack -- --fresh
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:github -- --fresh
NODE_OPTIONS="--max-old-space-size=40960" npm run collect:wiki -- --fresh
```

---

## 🤖 Model Training & Inspection

### Train GPT Model

```bash
# Local fast test (Tiny preset, 15M params)
PYTHONPATH=. python3 cli/train.py --preset tiny --epochs 3 --batch-size 4 --context-length 512

# GPU Training (Small preset ~124M params, saved to checkpoints/v1/)
PYTHONPATH=. python3 cli/train.py --preset small --epochs 5 --batch-size 16 --context-length 1024 --learning-rate 3e-4

# Train with explicit version tag (saved to checkpoints/v1_experiment/)
PYTHONPATH=. python3 cli/train.py --preset small --version v1_experiment --epochs 5
```

### Inspect Model & Checkpoints

```bash
# Auto-discover highest version checkpoint (checkpoints/v2/ > checkpoints/v1/)
python inspect_model.py

# Inspect specific checkpoint
python inspect_model.py --checkpoint checkpoints/v1/best_checkpoint_small.pt

# Output raw JSON manifest
python inspect_model.py --json
```

### Evaluate Test Set & Text Generation

```bash
# Evaluate test set (auto-updates model_manifest.json)
PYTHONPATH=. python3 cli/evaluate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer --split test

# Interactive terminal chat / generation REPL
PYTHONPATH=. python3 cli/generate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer
```

---

## 🎓 Stage 2: Supervised Fine-Tuning (SFT) Platform (Nylon V1)

Transform base pretrained models into **Nylon V1**, an instruction-following conversational assistant created by **Abdulwarith**.

```bash
# 1. Build Multi-Pillar 50k SFT Dataset (Code 35%, Reasoning 30%, Chat 25%, Constraints 10%)
python -m cli.sft.data.build_dataset --config config/yaml/sft/sft_data.yaml --target 50000

# 2. Train SFT Model (Loss-masked on assistant turns)
python -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml

# 3. Run Post-SFT Instruction & Generation Evaluation (IFEval, Persona, Code Sandbox, Math, Safety)
python -m cli.sft.eval --config config/yaml/sft/sft_eval.yaml

# 4. Interactive Streaming Chat REPL
python -m cli.generate.chat --checkpoint checkpoints/sft/nylon_v1_final.pt
```

---

## 📦 Remote Backup & Restore

```bash
# Remote backup to Hugging Face
python3 backup/backup.py --repo your-username/crawler-backup --private

# Backup specific stages (e.g. checkpoints and models only)
python3 backup/backup.py --repo your-username/crawler-backup --only checkpoints models --private
```

---

## 📁 Directory Structure

```
.
├── backup/           # Hugging Face remote backup & restore tools
├── checkpoints/      # Versioned training checkpoints (checkpoints/v1/, checkpoints/v2/)
│   └── v1/
│       ├── best_checkpoint_small.pt
│       ├── checkpoint_small_final.pt
│       └── model_manifest.json
├── cli/              # Python CLI entrypoints (train, evaluate, generate, inspect)
├── config/           # Crawler source configurations (github, stackoverflow, docs, wiki)
├── data/             # Binary dataset files (train.bin, validation.bin, test.bin)
├── docs/             # Complete documentation & guides
├── llm/              # Core PyTorch GPT engine (model, loss, optimizer, scheduler, trainer)
├── models/           # Tokenizer vocabulary models
├── src/              # TypeScript crawler, extractor, transformer, and deduplication logic
├── requirements.txt  # Python package dependencies
└── package.json      # Node.js TypeScript dependencies
```

---

## 🧪 Testing

```bash
# Run TypeScript test suite
npm test

# Run Python test suite
pytest
```
