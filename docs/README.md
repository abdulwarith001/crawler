<div align="center">

# 📖 Nylon Documentation Hub

### *Architectural guides, production runbooks, and engineering specifications.*

</div>

---

> [!TIP]
> **New to the project?** Start with the **[Pipeline Command Ledger](PIPELINE_COMMANDS.md)** for copy-paste commands across all stages, or dive into the **[Two-Stage Pretraining Runbook](operations/TWO_STAGE_RUNBOOK.md)** for our foundation pretraining and specialist annealing protocol.

---

## ⚡ 1. Operations & Command Runbooks

Production execution manuals for local workstations, cloud GPU clusters, and disposable compute pods:

- **[Master Pipeline Commands](PIPELINE_COMMANDS.md)** — Complete, copy-paste execution ledger for all 10 crawling stages, tokenization, training, and evaluation.
- **[Two-Stage Pretraining Runbook](operations/TWO_STAGE_RUNBOOK.md)** — Core pretraining protocol for Stage 1 Foundation and Stage 2 Specialist Annealing.
- **[Distributed Multi-GPU Training](operations/MULTI_GPU_TRAINING.md)** — DDP execution guide, batch invariant calculations, and GPU cluster topologies.
- **[Disposable Server Setup](operations/DISPOSABLE_SERVER_GUIDE.md)** — Turnkey environment provisioning and runbook for RunPod and cloud instances.
- **[Deep Systems Architecture](operations/PROJECT_ARCHITECTURE.md)** — Comprehensive engineering specification of the Python LLM modeling and CLI subsystem.
- **[Budget & VRAM Planning](operations/BUDGET_CHUNKED_TRAINING.md)** — Hardware memory calculations and chunked pretraining strategies.
- **[Artifact Export & Quantization](operations/DEPLOYMENT_AND_EXPORT.md)** — Checkpoint conversion, Hugging Face publishing, and GGUF quantization.

---

## 🌊 2. The Sovereign Data Foundry (`docs/pipeline/`)

A 10-stage verifiable curation engine transforming raw web crawls into high-density pretraining tokens:

| Stage | Focus & Document | Highlights |
|:---|:---|:---|
| **01–02 Ingestion** | **[Collectors](pipeline/COLLECTORS.md)** & **[Extractors](pipeline/EXTRACTORS.md)** | Concurrent crawling across 9 sources with multi-worker AST extraction. |
| **03–04 Quality** | **[Transformers](pipeline/TRANSFORMERS.md)** & **[Validator](pipeline/VALIDATOR.md)** | AST-aware code filtering, LaTeX syntax validation, and strict schema gates. |
| **05 Deduplication** | **[Deduplication Engine](pipeline/DEDUPLICATION_ENGINE.md)** | 5-stage parallel pipeline: Exact SHA-256, SimHash, and MinHash LSH. |
| **06–07 Selection** | **[Selection](pipeline/SELECTION.md)** & **[Stratified Splitter](pipeline/DATASET_SPLITTER.md)** | Dynamic soft-budgeting, whole-repo balancing, and zero-leakage 95/3/2 splits. |
| **08–10 Assembly** | **[Corpus Builder](pipeline/CORPUS_BUILDER.md)**, **[Parquet](pipeline/PARQUET_EXPORT.md)**, **[Backup](pipeline/BACKUP.md)** | Immutable release manifests, compressed Parquet export, and atomic cloud backup. |

---

## 🧠 3. Foundation Pre-Training Stack (`docs/trainer/`)

First-principles modeling, zero-copy binary token streaming, and PyTorch pretraining:

- **[Nylon Pre-Training Manual](trainer/TRAINING_GUIDE.md)** — End-to-end walkthrough: BPE Tokenizer training, memory-mapped binary sharding (`uint16`), and distributed pretraining.
- **[Checkpoint Manifest Specification](trainer/MANIFEST.md)** — Reproducibility guarantees, cryptographic hash tracking, and run metadata schema.
- **[Empirical Model Findings](trainer/MODEL_FINDINGS.md)** — Loss curves, scaling behavior, and curriculum dynamics across token mixtures.

---

## 🎯 4. Post-Training Alignment & Evaluation Suite

A verifiable 3-tier post-training stack transforming base models into reasoning assistants:

```
                  ┌────────────────────────────────────────┐
                  │   Pretrained Foundation Checkpoint     │
                  └───────────────────┬────────────────────┘
                                      │
                                      ▼
   Stage 3: SFT ────────────► Stage 4: Verifiable RL ────────► Stage 5: DPO
   • Multi-Pillar Mixture     • GRPO Policy Optimization       • Direct Preference
   • Document-Isolated Mask   • Sandboxed Code Verifiers       • Length Normalization
   [SFT Hub](sft/README.md)     [RL Hub](rl/README.md)           [DPO Hub](dpo/README.md)
                                      │
                                      ▼
                        Academic Benchmark Harness
            GSM8K • HumanEval • MBPP • MMLU • ARC • HellaSwag
                        [Benchmark Hub](benchmarks/README.md)
```

- **[Stage 3: Supervised Fine-Tuning](sft/README.md)** — Multi-pillar instruction mixtures, document-isolated sequence packing, and NEFTune noise regularization.
- **[Stage 4: Verifiable Reasoning RL](rl/README.md)** — Group Relative Policy Optimization (GRPO) with sandboxed Python/math execution verification.
- **[Stage 5: Direct Preference Optimization](dpo/README.md)** — Contrastive preference pair optimization with length normalization to eradicate verbosity bias.
- **[Automated Benchmark Platform](benchmarks/README.md)** — Automated Pass@1 and multiple-choice evaluation across reasoning and coding benchmarks.

---

## 💬 5. Inference & Autoregressive Sampling (`docs/generate/`)

Low-latency decoding kernels and interactive user interfaces:

- **[Generation & Inference Hub](generate/README.md)** — Overview, architecture flow, and quick decision matrix.
- **[Raw Generation CLI (`RUN.md`)](generate/RUN.md)** — Single-prompt completions, interactive prompt REPL, and per-token logit diagnostics.
- **[Conversational Chat CLI (`CHAT.md`)](generate/CHAT.md)** — Multi-turn ChatML REPL, dynamic context pruning, and `<thought>` reasoning trace streaming.
- **[Core Sampler Engine (`SAMPLER.md`)](generate/SAMPLER.md)** — Mathematical formulations for temperature scaling, nucleus top-$p$, repetition penalties, and leakage-safe stop buffering.

---

<div align="center">

*For future architecture trajectories and scaling plans, explore the **[Nylon V2 Roadmap](roadmaps/NYLON_V2_ROADMAP.md)**.*

</div>
