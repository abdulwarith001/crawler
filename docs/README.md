# 📖 Documentation Hub

Central documentation hub for the AI Multi-Source Data Crawler, Sharding Pipeline, Nylon 1.06B Pre-Training Engine, and Post-Training Alignment Stack (SFT, Verifiable RL, DPO).

---

## 🗺️ Master Command References & Runbooks

| Guide | Location | Description |
|:------|:---------|:------------|
| **[TWO_STAGE_RUNBOOK.md](operations/TWO_STAGE_RUNBOOK.md)** | `docs/operations/TWO_STAGE_RUNBOOK.md` | **Core pretraining runbook** — Stage 1 Foundation (120B target) & Stage 2 Specialist Annealing (7.43B target). |
| **[PIPELINE_COMMANDS.md](PIPELINE_COMMANDS.md)** | `docs/PIPELINE_COMMANDS.md` | **Master command reference** — all pipeline stages, sharding, and training commands, copy-paste ready. |
| **[MULTI_GPU_TRAINING.md](operations/MULTI_GPU_TRAINING.md)** | `docs/operations/MULTI_GPU_TRAINING.md` | Distributed DDP execution guide, batch invariant calculations, and GPU cluster topology. |
| **[DISPOSABLE_SERVER_GUIDE.md](operations/DISPOSABLE_SERVER_GUIDE.md)** | `docs/operations/DISPOSABLE_SERVER_GUIDE.md` | Complete RunPod / disposable cloud GPU setup and execution guide. |
| **[DEPLOYMENT_AND_EXPORT.md](operations/DEPLOYMENT_AND_EXPORT.md)** | `docs/operations/DEPLOYMENT_AND_EXPORT.md` | Model artifact export, Hugging Face publishing, and GGUF quantization. |
| **[Generation & Chat Hub](generate/README.md)** | `docs/generate/README.md` | Single-prompt completions, interactive Chat REPL, and low-level sampling engine. |
| **[BUDGET_CHUNKED_TRAINING.md](operations/BUDGET_CHUNKED_TRAINING.md)** | `docs/operations/BUDGET_CHUNKED_TRAINING.md` | Hardware memory planning, chunked dataset pretraining, and VRAM management. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | `docs/ARCHITECTURE.md` | High-level system architecture diagrams and stage responsibility matrix. |

---

## ⚡ Text Generation & Interactive Chat (`docs/generate/`)

Comprehensive manuals and technical specifications for model inference, real-time token streaming, and conversational chat:

| Guide | Location | What it covers |
|:------|:---------|:---------------|
| **[Generation Hub](generate/README.md)** | `docs/generate/README.md` | Inference overview, architecture map, and quick-start cheat-sheet. |
| **[Raw Generation CLI](generate/RUN.md)** | `docs/generate/RUN.md` | `cli.generate.run`: Unconditional and prompt completions, logit diagnostics, and `generation.yaml`. |
| **[Interactive Chat CLI](generate/CHAT.md)** | `docs/generate/CHAT.md` | `cli.generate.chat`: Multi-turn ChatML REPL, dynamic context pruning, `<thought>` CoT streaming, and `chat.yaml`. |
| **[Sampler Engine](generate/SAMPLER.md)** | `docs/generate/SAMPLER.md` | `llm/generate/sampler.py`: Mathematical formulations for temperature, top-$k$, nucleus top-$p$, repetition penalties, and leakage-safe stop buffering. |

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

## 🧠 Model Pre-Training Stack (`docs/trainer/`)

Documentation for custom BPE Tokenizer training, zero-copy binary sharded streaming, and PyTorch Nylon 1.06B distributed pretraining:

| Document | Location | What it covers |
|:---------|:---------|:---------------|
| **[TRAINING_GUIDE.md](trainer/TRAINING_GUIDE.md)** | `docs/trainer/TRAINING_GUIDE.md` | **Nylon 1.06B Manual**: Tokenizer (`65,536` vocab) → High-throughput binary sharding → Foundation Pretraining (24L, 2048D, 4096 context) → Inference REPL. |
| **[MANIFEST.md](trainer/MANIFEST.md)** | `docs/trainer/MANIFEST.md` | Checkpoint metadata, manifest specifications, and reproducibility tracking. |
| **[MODEL_FINDINGS.md](trainer/MODEL_FINDINGS.md)** | `docs/trainer/MODEL_FINDINGS.md` | Empirical training results, loss curves, and data distribution analysis. |

---

## 🎯 Post-Training Alignment & Evaluation Stack

| Subsystem | Documentation Hub | Core Guides | What it covers |
|:----------|:------------------|:------------|:---------------|
| **Stage 3 SFT** | **[SFT Docs Hub](sft/README.md)** | • [Data Platform](sft/DATA_PLATFORM.md)<br>• [Training Engine](sft/TRAINING.md)<br>• [Evaluation](sft/EVALUATION.md) | 5-pillar instruction mixture (60k samples), document-isolated sequence packing, NEFTune, and Pass@1 benchmarks. |
| **Stage 4 RL** | **[RL Docs Hub](rl/README.md)** | • [Data Platform](rl/DATA_PLATFORM.md)<br>• [Training Engine](rl/TRAINING.md)<br>• [Evaluation](rl/EVALUATION.md) | Verifiable Reasoning Reinforcement Learning (GRPO), sandboxed execution verifiers, multi-attempt reflection. |
| **Stage 5 DPO** | **[DPO Docs Hub](dpo/README.md)** | • [Data Platform](dpo/DATA_PLATFORM.md)<br>• [Training Engine](dpo/TRAINING.md)<br>• [Evaluation](dpo/EVALUATION.md) | Direct Preference Optimization (20k pairs), zero-preamble directness, non-preachy safety, length normalization. |
| **Academic Benchmarks** | **[Benchmarks Hub](benchmarks/README.md)** | • [Data Platform](benchmarks/BENCHMARK_DATA.md)<br>• [Execution Manual](benchmarks/BENCHMARK_PLATFORM.md) | Multi-benchmark automated evaluation harness (GSM8K, HumanEval, MBPP, MMLU, ARC, HellaSwag, OpenBookQA). |

---

## 🗺️ Architecture & Roadmaps

| Document | Location | Description |
|:---------|:---------|:------------|
| **[NYLON_V2_ROADMAP.md](roadmaps/NYLON_V2_ROADMAP.md)** | `docs/roadmaps/NYLON_V2_ROADMAP.md` | Nylon V2 scaling roadmap, GQA (8 KV heads), RoPE positional embeddings, and 1.5B–3B targets. |
