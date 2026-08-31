# 🧠 Complete GPT Foundation Model Training Manual (V3)

This document provides a detailed breakdown of the **4 core steps** for preparing training data, training the 65,536-token vocabulary, streaming zero-copy binary shards, and launching pre-training for **500M, 1B, 3B, and 5B** models.

---

## 🗺️ V3 End-to-End Training Flow

```text
┌────────────────────────────────────────┐
│ 1. Sample Balanced Tokenizer Corpus    │  cli/data/prepare_tokenizer_sample.py
│ (Quota-Enforced: 35% Code, 25% Math)   │  Input: config/yaml/prepare_tokenizer.yaml ──> Output: output/tokenizer/train.txt
└───────────────────┬────────────────────┘
                    │
┌───────────────────▼────────────────────┐
│ 2. Train 65k Production Tokenizer      │  cli/pretraining/train_tokenizer.py
│ (Single-digit digits & African diacritics) Input: config/yaml/tokenizer.yaml ──> Output: models/v3/tokenizer/
└───────────────────┬────────────────────┘
                    │
┌───────────────────▼────────────────────┐
│ 3. Curate & Shard Full Corpus (8-Stage)│  cli/data/curate_and_shard.py
│ (AST filter, MinHash LSH, 13-gram test)│  Input: config/data_pipeline.yaml ──> Output: data/shards/shard_*.bin
└───────────────────┬────────────────────┘
                    │
┌───────────────────▼────────────────────┐
│ 4. Pre-Train Model (DDP / FSDP ZeRO-3) │  cli/pretraining/train.py
│ (RMSNorm, RoPE, SwiGLU, GQA, WSD)      │  Input: config/yaml/train.yaml ──> Output: checkpoints/v3_base/
└────────────────────────────────────────┘
```

---

## Step 1: Prepare Tokenizer Corpus (`cli/data/prepare_tokenizer_sample.py`)

Samples a balanced, representative multi-domain sample with strict, independent byte quotas:
- **35% Polyglot Code** (Python, TypeScript, JavaScript, Rust, C++, Go, Java, SQL, Bash)
- **25% Mathematical LaTeX & Reasoning**
- **25% High-Quality Educational Prose**
- **15% Curated African Languages** (Yoruba, Hausa, Igbo, Swahili)

```bash
PYTHONPATH=. python3 cli/data/prepare_tokenizer_sample.py \
  --config config/yaml/prepare_tokenizer.yaml
```

**Output:** `output/tokenizer/train.txt` and `output/tokenizer/corpus_manifest.json`.

---

## Step 2: Train 65,536-Vocabulary Tokenizer (`cli/pretraining/train_tokenizer.py`)

Learns subword merge rules using `ProductionPretokenizer`:
- Single-digit arithmetic splitting (`\d`) to eliminate arithmetic hallucinations.
- Atomic space indentation runs (2, 4, 8 spaces).
- Special reserved tokens: `<think>`, `</think>`, `<solution>`, `</solution>`, `<eos>`, `<pad>`.

```bash
PYTHONPATH=. python3 cli/pretraining/train_tokenizer.py \
  --config config/yaml/tokenizer.yaml \
  --verbose \
  --stats
```

**Output:** `models/v3/tokenizer/` (`tokenizer.json`, `vocab.json`, `merges.txt`, `metadata.json`).

---

## Step 3: Curate & Shard Dataset (`cli/data/curate_and_shard.py`)

Runs the 8-stage production pipeline to produce 50M-token binary chunks (`shard_00000.bin`):

```bash
PYTHONPATH=. python3 cli/data/curate_and_shard.py \
  --config config/yaml/data_pipeline.yaml
```

To inspect and decode tokens from binary shards:
```bash
PYTHONPATH=. python3 cli/data/inspect_shards.py \
  --manifest data/shards/corpus_manifest.json \
  --tokenizer models/v3/tokenizer \
  --num-samples 3
```

---

## Step 4: Launch Stage 1 Pre-Training (`cli/pretraining/train.py`)

Supports presets from **500M** to **5B** with PyTorch FSDP, Activation Checkpointing, WSD scheduler, and Z-Loss:

### Supported Model Presets:
- `5b`: ~5.03B params ($L=32, d=3584, h_q=28, h_{kv}=4, d_{\text{mlp}}=10240$)
- `3b`: ~3.05B params ($L=36, d=2560, h_q=32, h_{kv}=8, d_{\text{mlp}}=7680$)
- `1b`: ~1.05B params ($L=28, d=1536, h_q=16, h_{kv}=4, d_{\text{mlp}}=5376$)
- `500m`: ~474M params ($L=24, d=1024, h_q=16, h_{kv}=4, d_{\text{mlp}}=3584$)

### Launching Commands:

```bash
# 1. Single GPU / Mac Local Training
PYTHONPATH=. python3 cli/pretraining/train.py \
  --config config/yaml/train.yaml

# 2. Multi-GPU Cluster Training (FSDP / DDP)
PYTHONPATH=. torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py \
  --config config/yaml/train.yaml

# 3. Diagnostic Pilot Validation (Smoke test before massive compute spend)
PYTHONPATH=. python3 cli/pretraining/validate_pilot.py \
  --config config/yaml/train.yaml \
  --preset 500m \
  --steps 20
```
