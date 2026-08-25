# 📖 Documentation Hub

Central documentation hub for the AI Multi-Source Data Crawler, Processing Pipeline, and Custom GPT Training Engine.

---

## 🗺️ Master Command References

| Guide | Location | Description |
|:------|:---------|:------------|
| **[PIPELINE_COMMANDS.md](PIPELINE_COMMANDS.md)** | `docs/PIPELINE_COMMANDS.md` | **Master command reference** — all 10 pipeline stages + training commands, copy-paste ready. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | `docs/ARCHITECTURE.md` | High-level system architecture diagrams and stage responsibility matrix. |
| **[DISPOSABLE_SERVER_GUIDE.md](DISPOSABLE_SERVER_GUIDE.md)** | `docs/DISPOSABLE_SERVER_GUIDE.md` | Complete RunPod / disposable cloud GPU setup and execution guide. |

---

## 📂 Data Preparation Pipeline (`docs/pipeline/`)

Detailed architectural documentation for each of the 10 data preparation stages:

| Stage | Document | Location | What it covers |
|:------|:---------|:---------|:---------------|
| **Stage 1** | **[COLLECTORS.md](pipeline/COLLECTORS.md)** | `docs/pipeline/COLLECTORS.md` | GitHub, Books, Stack Overflow, DevDocs, Wikipedia Dump, Reddit, CP, Common Crawl collectors. |
| **Stage 2** | **[EXTRACTORS.md](pipeline/EXTRACTORS.md)** | `docs/pipeline/EXTRACTORS.md` | Multi-worker parallel extraction engines and raw-to-JSONL parsing. |
| **Stage 3** | **[TRANSFORMERS.md](pipeline/TRANSFORMERS.md)** | `docs/pipeline/TRANSFORMERS.md` | Pretraining & instruction document formatting, quality scoring, and AST code blocks. |
| **Stage 4** | **[VALIDATOR.md](pipeline/VALIDATOR.md)** | `docs/pipeline/VALIDATOR.md` | Universal schema quality gates, boilerplate filters, and UTF-8 verification. |
| **Stage 5** | **[DEDUPLICATION_ENGINE.md](pipeline/DEDUPLICATION_ENGINE.md)** | `docs/pipeline/DEDUPLICATION_ENGINE.md` | 5-stage parallel deduplication (SimHash, MinHash LSH, AST fingerprints, Normalized Hashes). |
| **Stage 6** | **[SELECTION.md](pipeline/SELECTION.md)** | `docs/pipeline/SELECTION.md` | Dynamic soft-budgeting and atomic whole-repository balancing across 9 sources. |
| **Stage 7** | **[DATASET_SPLITTER.md](pipeline/DATASET_SPLITTER.md)** | `docs/pipeline/DATASET_SPLITTER.md` | Zero-memory two-pass stratified 95/3/2 train/val/test dataset partitioning. |
| **Stage 8** | **[CORPUS_BUILDER.md](pipeline/CORPUS_BUILDER.md)** | `docs/pipeline/CORPUS_BUILDER.md` | Immutable master pretraining release bundle assembly and manifest generation. |
| **Stage 9** | **[PARQUET_EXPORT.md](pipeline/PARQUET_EXPORT.md)** | `docs/pipeline/PARQUET_EXPORT.md` | High-compression sharded Parquet generation and single-commit Hugging Face publishing. |
| **Stage 10**| **[BACKUP.md](pipeline/BACKUP.md)** | `docs/pipeline/BACKUP.md` | Resumable chunked pipeline synchronization and stage restore utilities. |

---

## 🧠 Model Training Stack (`docs/trainer/`)

Documentation for custom BPE Tokenizer training, binary stream encoding, and PyTorch GPT pretraining:

| Document | Location | What it covers |
|:---------|:---------|:---------------|
| **[TRAINING_GUIDE.md](trainer/TRAINING_GUIDE.md)** | `docs/trainer/TRAINING_GUIDE.md` | **4-step training manual**: Tokenizer (`32,768` vocab) → Encode Binary (`2048` context) → Train GPT (`336M`) → Inference REPL. |
| **[MANIFEST.md](trainer/MANIFEST.md)** | `docs/trainer/MANIFEST.md` | Checkpoint metadata, manifest specifications, and reproducibility tracking. |
| **[MODEL_FINDINGS.md](trainer/MODEL_FINDINGS.md)** | `docs/trainer/MODEL_FINDINGS.md` | Empirical training results, loss curves, and data distribution analysis. |

---

## 🎯 Post-Training & Alignment Stack

| Guide | Location | Description |
|:------|:---------|:------------|
| **[SFT.md](SFT.md)** | `docs/SFT.md` | Stage 2 Supervised Fine-Tuning instruction format, capability pillars & data pipeline. |
| **[DPO Docs Hub](dpo/README.md)** | `docs/dpo/README.md` | Stage 3 Direct Preference Optimization: [Data Platform](dpo/DATA_PLATFORM.md), [Training Engine](dpo/TRAINING.md), [Evaluation](dpo/EVALUATION.md). |
| **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)** | `docs/EVALUATION_GUIDE.md` | Multi-benchmark automated evaluation harness (HumanEval, MBPP, perplexity). |
| **[EVALUATION_DEEP_DIVE.md](EVALUATION_DEEP_DIVE.md)** | `docs/EVALUATION_DEEP_DIVE.md` | In-depth breakdown of evaluation metrics, scoring formulas, and side-by-side comparison. |
