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

Detailed reference: [docs/trainer/TRAINING_GUIDE.md](file:///Users/engmare/personal-projects/crawler/docs/trainer/TRAINING_GUIDE.md)

```
output/selected/ → 1. prepare:tokenizer → 2. train_tokenizer.py → 3. encode_corpus.py → 4. train.py
```

### Step 1: Prepare & Train BPE Tokenizer (32,768 Vocab)

1. Sample a deterministic ~100M token pretraining corpus directly from selected sources:
```bash
npm run prepare:tokenizer
```
**Output:** `output/tokenizer/train.txt`, `train.jsonl`, `tokenizer_manifest.json`

2. Train 32,768-vocab BPE subword vocabulary and merge rules (~20 seconds):
```bash
PYTHONPATH=. python3 cli/pretraining/train_tokenizer.py --config config/yaml/tokenizer/train.yaml --stats
```
**Output:** `models/v2/tokenizer/` (`tokenizer.json`, `vocab.json`, `merges.txt`, `metadata.json`)

---

### Step 2: Encode 3.17B Corpus to Binary Streams

Converts assembled final dataset text files (`output/final/train.txt`, `validation.txt`, `test.txt`) into zero-copy binary token streams (`train.bin`, `validation.bin`, `test.bin`):

```bash
# High-speed multi-worker encoding (1M+ tokens/sec on multi-core CPUs):
PYTHONPATH=. python3 cli/pretraining/encode_corpus.py \
    --corpus output/final \
    --tokenizer models/v2/tokenizer \
    --output data/v2 \
    --num-workers 8 \
    --stats
```

**Output:** `data/v2/train.bin`, `data/v2/validation.bin`, `data/v2/test.bin`, `data/v2/metadata.json`

---

### Step 3: Train 336M Custom GPT Model @ 2048 Context

Trains autoregressive language model on the binary token stream:

### Step 5: GPT Foundation Model Pre-training (Single & Multi-GPU DDP)

Comprehensive Guide: [docs/operations/MULTI_GPU_TRAINING.md](operations/MULTI_GPU_TRAINING.md)

#### Option A: Multi-GPU Training (`torchrun` DDP on RunPod / Cloud)
```bash
# Auto-detect all available GPUs on the node (2x, 4x, or 8x GPUs):
torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml

# Or explicitly launch on 4 GPUs:
torchrun --standalone --nproc_per_node=4 cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

#### Option B: Single-GPU Training (Preserves Existing Path)
```bash
PYTHONPATH=. python3 cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

> [!TIP]
> **Persistent Multi-GPU Cloud Training (`tmux` / `nohup`)**:
> Run inside `tmux` so training continues uninterrupted across SSH disconnects:
> ```bash
> tmux new -s train
> torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml
> # Detach with Ctrl+B then D. Re-attach later with: tmux attach -t train
> ```

> [!IMPORTANT]
> **Step-Level Resuming from a Checkpoint**:
> If training stops or a spot instance is preempted, resume seamlessly from any saved step checkpoint with exact sample cursor and RNG state restoration:
> ```bash
> torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py \
>     --config config/yaml/stage1/train.yaml \
>     --resume checkpoints/v2/checkpoint_medium_step_25000.pt
> ```

### Step 6: Automated Foundation Model Academic Benchmarking

Detailed reference: [docs/benchmarks/README.md](benchmarks/README.md) (Data platform: [docs/benchmarks/BENCHMARK_DATA.md](benchmarks/BENCHMARK_DATA.md), Runner manual: [docs/benchmarks/BENCHMARK_PLATFORM.md](benchmarks/BENCHMARK_PLATFORM.md))

```bash
# 1. Fetch and cache official academic benchmark datasets
python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml --all

# 2. Run Comprehensive Full Benchmark Pass (All 6 Suites across 8 Pillars)
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml

# 3. Fast Multi-Domain Language Modeling & Perplexity Evaluation
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite language_modeling

# 4. Mathematical Reasoning Benchmark (OpenAI GSM8K CoT numeric extraction)
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite reasoning --limit 50

# 5. Sandboxed Python Code Execution Benchmark (HumanEval & MBPP Pass@1)
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite code
```

**Output:** Versioned run report under `evaluations/benchmark/` containing `summary_report.md`, `summary_report.json`, and per-suite breakdown payloads.

---

### Step 7: Text Generation & Interactive REPL

Runs interactive terminal chat REPL or single prompt inference:

```bash
# Interactive REPL mode
PYTHONPATH=. python3 cli/pretraining/generate.py \
    --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
    --tokenizer models/v2/tokenizer

# Single prompt execution
PYTHONPATH=. python3 cli/pretraining/generate.py \
    --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
    --tokenizer models/v2/tokenizer \
    --prompt "Write a TypeScript function to stream JSONL:" \
    --max-new-tokens 150
```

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
# 1. Fetch benchmark datasets (HumanEval, GSM8K, MMLU, ARC, HellaSwag)
PYTHONPATH=. python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml

# 2. Run academic benchmark evaluation on any checkpoint
PYTHONPATH=. python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml

# 3. Or pass options directly via CLI flags
PYTHONPATH=. python3 -m cli.benchmark.run \
    --checkpoint checkpoints/best_checkpoint.pt \
    --tokenizer models/tokenizer \
    --suite all \
    --split validation
```

**Output:** Immutable run directory `evaluations/base/<model_name>/<checkpoint_tag>/<run_id>/` containing `eval_manifest.json`, `summary.json`, `summary.md`, and per-pillar breakdown JSONs. See [EVALUATION.md](file:///Users/engmare/personal-projects/crawler/docs/pipeline/EVALUATION.md) for full details.

### Step 7: Text Generation & Interactive Chat

Runs interactive terminal REPL, single prompt completion, or conversational SFT/RL/DPO chat. For complete documentation, see the **[Generation Hub](generate/README.md)**, **[Raw Generation CLI Guide](generate/RUN.md)**, and **[Interactive Chat CLI Guide](generate/CHAT.md)**:

```bash
# 1. Base Model Text Generation (loads config/yaml/generate/generation.yaml automatically)
PYTHONPATH=. python3 -m cli.generate.run

# 2. Single Prompt Completion
PYTHONPATH=. python3 -m cli.generate.run \
    --checkpoint checkpoints/best_checkpoint.pt \
    --tokenizer models/tokenizer \
    --prompt "def quick_sort(arr):" \
    --max-new-tokens 150 \
    --temperature 0.2

# 3. Interactive Conversational Chat (loads config/yaml/generate/chat.yaml automatically)
PYTHONPATH=. python3 -m cli.generate.chat

# 4. Chat with Explicit Checkpoint & Reasoning Options
PYTHONPATH=. python3 -m cli.generate.chat \
    --checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt \
    --tokenizer models/tokenizer \
    --show-thoughts
```

---

## 🎓 Stage 2: Supervised Fine-Tuning (SFT) Pipeline

Transforms the pretrained base model into a conversational AI assistant using our 4-pillar instruction taxonomy (Coding, Reasoning CoT, Multi-Turn Chat, and Constraints):

### 1. Build Multi-Pillar SFT Dataset
Acquires raw datasets, normalizes schemas, filters code fences/fluff, deduplicates, and splits into train/val:
```bash
# Full build (50,000 target samples from config/yaml/sft/sft_data.yaml):
PYTHONPATH=. python3 -m cli.sft.data.build_dataset

# Fast development build (1,000 samples):
PYTHONPATH=. python3 -m cli.sft.data.build_dataset --target 1000
```

### 2. SFT Training Loop
Trains on `output/sft/final/train.jsonl` with assistant-only loss masking and validation tracking:
```bash
PYTHONPATH=. python3 -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml
```

### 3. Interactive SFT Terminal Chat
```bash
PYTHONPATH=. python3 -m cli.generate.chat --checkpoint checkpoints/sft/best_checkpoint.pt
```

For complete documentation, see [`docs/sft/README.md`](file:///Users/engmare/personal-projects/crawler/docs/sft/README.md).

---

## Stage 3 Post-Training: Direct Preference Optimization (DPO)

Aligns the SFT model with preference pairs $(x, y_w, y_l)$ across 4 capability pillars (Code, Reasoning, Conversation, Safety).

### 1. Build Multi-Pillar DPO Preference Dataset (100k Pairs)
Ingests, deduplicates, and scrubs competitor identities:
```bash
# Build production 100k DPO dataset:
PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo/dpo_data.yaml

# Fast dry-run build (50 pairs):
PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo/dpo_data.yaml --max_pairs 50
```

### 2. Inspect DPO Preference Pairs
```bash
PYTHONPATH=. python3 cli/dpo/data/inspect_dpo.py --file output/dpo/train.jsonl --num_samples 3
```

### 3. DPO Dual-Model Training Engine
Trains policy model against a frozen reference model using Bradley-Terry loss:
```bash
# Single GPU:
PYTHONPATH=. python3 cli/dpo/train/train_dpo.py --config config/yaml/dpo/dpo.yaml

# Distributed Multi-GPU (2x RTX 5090):
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONPATH=. torchrun --nproc_per_node=2 -m cli.dpo.train.train_dpo --config config/yaml/dpo/dpo.yaml
```

### 4. Post-DPO Alignment Evaluation
```bash
PYTHONPATH=. python3 cli/dpo/eval.py --config config/yaml/dpo/dpo_eval.yaml
```

For complete documentation, see [`docs/dpo/README.md`](file:///Users/engmare/personal-projects/crawler/docs/dpo/README.md).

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

## Stage 4: Verifiable Reasoning Reinforcement Learning (VRRL)

Post-training stage that trains the DPO/SFT model checkpoint via verifiable problem-solving experience (Math, Coding, Algorithms).

```bash
# 1. Compile 4-pillar verifiable dataset (Tools, Constraints, Coding, Math)
PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml

# 2. Interactive probe of a single problem
python3 -m cli.rl.tools.run_problem --problem output/rl/test_problems.jsonl --max_attempts 3

# 3. Run Stage 4 RL training (GRPO)
python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/rl/rl.yaml

# 4. Quick dry-run (test execution pipeline)
python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/rl/rl.yaml --dry_run

# 5. Held-out benchmark evaluation
python3 -m cli.rl.evaluate.evaluate_verifiable_rl \
    --checkpoint checkpoints/rl/best.pt \
    --baseline_checkpoint checkpoints/sft/best_checkpoint_medium.pt \
    --dataset_path output/rl/test_problems.jsonl

# 6. Run scientific ablation studies
python3 -m cli.rl.experiments.run_ablation --config config/yaml/rl/rl.yaml
```

---

---

## Stage 8 (V3): Multi-Domain Tokenization & Sharded Pre-Training

```bash
# 1. Prepare quota-enforced multi-domain tokenizer dataset (35% Code, 25% Math, 25% Edu, 15% African)
PYTHONPATH=. python3 cli/data/prepare_tokenizer_sample.py --config config/yaml/tokenizer/prepare.yaml

# 2. Train production 65,536-vocabulary tokenizer
PYTHONPATH=. python3 cli/pretraining/train_tokenizer.py --config config/yaml/tokenizer/train.yaml --verbose --stats

# 3. Curate & Shard full corpus into 50M-token binary chunks (8-Stage AST/MinHash/13-gram)
PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/stage1/data_pipeline.yaml

# 4. Inspect binary shard tokens
PYTHONPATH=. python3 cli/data/inspect_shards.py --manifest data/shards/corpus_manifest.json --tokenizer models/v3/tokenizer

# 5. Run diagnostic pilot pre-training validation
PYTHONPATH=. python3 cli/pretraining/validate_pilot.py --config config/yaml/stage1/train.yaml --preset 500m

# 6. Launch full Stage 1 Pre-Training (500M, 1B, 3B, or 5B preset)
PYTHONPATH=. python3 cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

---

## Output Directory Structure

```
output/
├── tokenizer/               # Stage 1: Tokenizer corpus & manifest
│   ├── train.txt
│   └── corpus_manifest.json
├── corpus/                  # Stage 6-7: Crawled corpus
└── shards/                  # Stage 8: 50M-token binary pre-training shards
    ├── shard_00000.bin
    ├── shard_00001.bin
    └── corpus_manifest.json
```
