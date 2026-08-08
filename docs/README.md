# 📖 Documentation

Central documentation hub for the AI Web Crawler & GPT Training Pipeline.

---

## 🗺️ Quick Start

| Guide | Description |
|:------|:------------|
| [PIPELINE_COMMANDS.md](PIPELINE_COMMANDS.md) | **Master command reference** — all data pipeline + training commands, copy-paste ready. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | High-level system architecture diagram and stage responsibility matrix. |

---

## 📂 Data Pipeline (`docs/pipeline/`)

Detailed documentation for each of the 7 data preparation stages:

| Stage | Document | What it covers |
|:------|:---------|:---------------|
| Stage 1 | [COLLECTORS.md](pipeline/COLLECTORS.md) | GitHub, Documentation, Stack Overflow, Wikipedia collectors. |
| Stage 2 | [EXTRACTORS.md](pipeline/EXTRACTORS.md) | 8-worker parallel extraction engines, JSONL streaming. |
| Stage 3 | [TRANSFORMERS.md](pipeline/TRANSFORMERS.md) | LLM instruction document formatting, section filtering. |
| Stage 4 | [VALIDATOR.md](pipeline/VALIDATOR.md) | Quality gates, schema rules, UTF-8 checks. |
| Stage 5 | [DEDUPLICATION_ENGINE.md](pipeline/DEDUPLICATION_ENGINE.md) | MinHash & SimHash near-duplicate removal. |
| Stage 6 | [CORPUS_BUILDER.md](pipeline/CORPUS_BUILDER.md) | Immutable corpus release bundle, SHA-256 integrity hashing. |
| Stage 7 | [DATASET_SPLITTER.md](pipeline/DATASET_SPLITTER.md) | Deterministic train / val / test splitting. |

---

## 🧠 Model Training (`docs/trainer/`)

Documentation for the custom PyTorch GPT training stack:

| Document | What it covers |
|:---------|:---------------|
| [TRAINING_GUIDE.md](trainer/TRAINING_GUIDE.md) | **4-step training manual**: Tokenizer → Encode → Train → Generate. Full CLI argument reference. |
| [MODEL_FINDINGS.md](trainer/MODEL_FINDINGS.md) | Empirical training results, loss curves, data quality analysis. |
