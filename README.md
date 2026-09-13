<div align="center">

# 🧵 Nylon Engine

### *An end-to-end language model training stack built from first principles.*

<br/>

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Node.js 20+](https://img.shields.io/badge/node-20+-green.svg?style=flat-square&logo=node.js&logoColor=white)](https://nodejs.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-purple.svg?style=flat-square)](LICENSE)
[![Tests: 414 Passing](https://img.shields.io/badge/tests-414%20passed-brightgreen.svg?style=flat-square)](tests/)

</div>

---

Nylon is a research and engineering project for building compact, high-efficiency language models from raw data collection through distributed pretraining, post-training, and inference.

---

## 🎯 Why Nylon?

The central research thesis of Nylon is **high-efficiency compact intelligence**:

> **Can a relatively compact language model compete with substantially larger models on targeted coding, reasoning, and technical workloads through higher-density data composition, architectural discipline, specialist annealing, and verifiable post-training?**

Rather than treating model training as a black box that consumes commodity public datasets, Nylon treats the entire lifecycle—from data collection and AST-aware extraction to reward verification and inference—as a single engineering system.

---

## 📍 Current Status

Nylon is in active development with core subsystems implemented and tested:

- **Data Platform**: 10-stage asynchronous crawling, AST-aware extraction, MinHash LSH deduplication, and zero-leakage stratified dataset splitting.
- **Tokenization & Sharding**: Custom 65k-vocabulary BPE tokenizer with memory-mapped `uint16` binary sharding.
- **Architecture & Pretraining**: Decoder-only transformer (RoPE, GQA, SwiGLU, RMSNorm) with PyTorch DDP distributed execution and two-stage pretraining (Foundation + Specialist Annealing).
- **Post-Training Stack**: Supervised Fine-Tuning (SFT with document isolation), Verifiable Reasoning RL (GRPO with sandboxed code execution), and Direct Preference Optimization (DPO with length penalty normalization).
- **Inference Kernel**: Streaming autoregressive sampler with lookahead stop-string buffers, reasoning trace streaming, and multi-turn chat REPL.
- **Verification**: Automated academic benchmark harness (GSM8K, HumanEval, MBPP, etc.) and a 414-test regression suite.

---

## 💡 Building from First Principles

Nylon is built around a straightforward engineering conviction: **understand and control the critical layers of the system rather than hiding them behind high-level framework abstractions.**

- **No monolithic model-training framework**: Rather than relying on frameworks such as Hugging Face Transformers/Trainer or Megatron-LM, the transformer architecture, training loops, loss functions, dataloaders, post-training algorithms, and evaluation harnesses are implemented directly on top of native PyTorch.
- **Data as a first-class training component**: Data curation is treated with the same engineering rigor as modeling. Crawlers, AST extractors, MinHash deduplicators, and binary tokenizers transform unstructured sources into memory-mapped training shards.
- **Verifiable alignment over pure preference**: The post-training stack balances preference tuning (DPO) with verifiable reasoning reinforcement learning (VRRL / GRPO) backed by sandboxed execution environments.

---

## 🏛️ Architecture Overview

The codebase combines an asynchronous TypeScript data engine with a native PyTorch modeling and training backbone:

```
                            THE NYLON PIPELINE
 ┌────────────────────────────────────────────────────────────────────────┐
 │                         DATA PLATFORM                                  │
 │                     (TypeScript & Node.js)                             │
 │                                                                        │
 │   GitHub • StackOverflow • DevDocs • Wikipedia • Common Crawl • Books  │
 │                                  │                                     │
 │    ┌─────────────────────────────┴─────────────────────────────┐       │
 │    ▼                                                           ▼       │
 │  Parallel AST Extractors                          5-Stage Deduplication │
 │  (Markdown, Syntax Trees)                         (SimHash & MinHash)  │
 └──────────────────────────────────┬─────────────────────────────────────┘
                                    │ Clean Text Corpus
                                    ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                   TOKENIZATION & BINARY SHARDING                       │
 │                    (Custom Byte-Pair Encoder)                          │
 │                                                                        │
 │  • 65,536-Vocabulary Byte-Pair Encoder with byte-level fallbacks       │
 │  • Memory-Mapped Binary Token Streams (uint16 format)                  │
 │  • Stratified Partitioning (95% train / 3% val / 2% test)              │
 └──────────────────────────────────┬─────────────────────────────────────┘
                                    │ Binary Token Shards
                                    ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                      DISTRIBUTED PRETRAINING                           │
 │                           (Native PyTorch)                             │
 │                                                                        │
 │  • Decoder-Only Transformer (RoPE, GQA, SwiGLU, RMSNorm)               │
 │  • Distributed Data Parallel (DDP) Streaming Engine                    │
 │  • Two-Stage Protocol: Stage 1 Foundation & Stage 2 Specialist Anneal  │
 └──────────────────────────────────┬─────────────────────────────────────┘
                                    │ Pretrained Checkpoints
                                    ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                         POST-TRAINING STACK                            │
 │                                                                        │
 │   Stage 3: SFT             Stage 4: Reasoning RL       Stage 5: DPO    │
 │   • Multi-Pillar Mixture   • Verifiable GRPO           • Length-Normed │
 │   • Document Isolation     • Sandbox Execution         • Zero-Preamble │
 └──────────────────────────────────┬─────────────────────────────────────┘
                                    │ Aligned Checkpoints
                                    ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                          INFERENCE KERNEL                              │
 │                                                                        │
 │  • Streaming Autoregressive Sampler with Safe Stop-String Buffers      │
 │  • Reasoning Trace Streaming & Filtering                               │
 │  • Interactive Multi-Turn Conversational Chat REPL                     │
 └────────────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Engineering Principles

### 1. Domain-Driven Decoupling
The codebase strictly separates concerns into clean domains. Data collection and extraction operate independently of tensor geometry; transformer blocks operate independently of networking and storage protocols. Subsystems communicate exclusively through typed, declarative contracts.

### 2. Algorithmic Rigor & Determinism
Every mathematical operation—from causal attention shift masking to nucleus probability filtering and cosine learning rate schedules—is validated by comprehensive unit tests. Training and data processing pipelines are built for deterministic reproduction where supported by the underlying hardware, drivers, and numerical kernels.

### 3. Declarative Single Source of Truth
No hidden globals or magic configuration constants. All training runs, architecture configurations, sampling parameters, and data mixtures are defined in version-controlled YAML files under `config/yaml/`.

### 4. Efficient Memory-Mapped Streaming
To prevent host memory bottlenecks when training across large token corpora, datasets are pretokenized and serialized into memory-mapped binary shards (`uint16`). This minimizes CPU-side memory allocation and copying overhead while feeding batches continuously to GPU workers.

### 5. Verifiable Reward Signals
Post-training incorporates ground-truth verification alongside preference optimization:
- **Coding & Quantitative Reasoning** outputs are verified against sandboxed unit tests and arithmetic checks.
- **Instruction Encoders** enforce document-isolated causal attention masks on packed multi-turn sequences to prevent attention across independent training examples.
- **Preference Optimization (DPO)** incorporates length-penalty normalization to prevent verbosity bias from compromising conciseness.

---

## 🗺️ Documentation & Navigation

All operational guides, deployment runbooks, and command references are maintained in the documentation hub:

| Guide | Description |
|:---|:---|
| 📖 **[Documentation Hub](docs/README.md)** | The master directory and overview of all subsystem documentation. |
| ⚡ **[Pipeline Command Reference](docs/PIPELINE_COMMANDS.md)** | Complete command ledger for all 10 data stages, tokenization, training, and evaluation. |
| 🏗️ **[Systems Architecture](docs/operations/PROJECT_ARCHITECTURE.md)** | Deep technical specification detailing module hierarchies, tensor shapes, and CLI design. |
| 🚂 **[Two-Stage Pretraining Runbook](docs/operations/TWO_STAGE_RUNBOOK.md)** | Execution guide for foundation training and specialist domain annealing. |
| 🎯 **[Post-Training Platforms](docs/sft/README.md)** | Architectural manuals for Supervised Fine-Tuning (SFT), Verifiable Reasoning RL (GRPO), and DPO. |
| 💬 **[Inference & Chat Guide](docs/generate/README.md)** | Reference for raw token generation (`cli.generate.run`), conversational chat (`cli.generate.chat`), and the sampling engine. |

---

## 👤 Author

**Abdulwahab Abdulwarith**  
Website: [www.enigmare.xyz](https://www.enigmare.xyz)

