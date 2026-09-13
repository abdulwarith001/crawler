# 🏛️ Stage 3: Direct Preference Optimization (DPO) Platform for Nylon V1

Welcome to the **Nylon V1 Direct Preference Optimization (DPO)** suite. This subsystem aligns the Supervised Fine-Tuned (SFT) model with human preferences, teaching the model to eliminate boilerplate fluff, favor direct and clean code, and perform rigorous step-by-step reasoning.

---

## 🏛️ Three-Pillar Subsystem Architecture

Stage 3 is cleanly partitioned into three dedicated subsystems mirroring Stage 2 SFT:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. DPO DATA PLATFORM (20k Multi-Corpus Preference Engineering)              │
│    • Config: config/yaml/dpo/dpo_data.yaml                                  │
│    • Code: llm/dpo/data/ & cli/dpo/data/                                    │
│    • CLI: python -m cli.dpo.data.build_dataset                              │
│    • Output: output/dpo/train.jsonl & val.jsonl & dataset_manifest.json     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. DPO TRAINING ENGINE (Dual-Model Policy & Frozen Reference Alignment)     │
│    • Config: config/yaml/dpo/dpo.yaml                                       │
│    • Code: llm/dpo/train/ & cli/dpo/train/                                  │
│    • CLI: python -m cli.dpo.train.train_dpo                                 │
│    • Output: checkpoints/dpo/best_checkpoint_medium_dpo.pt                  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. DPO EVALUATION PLATFORM (Preference Accuracy, Margin & Drift Benchmark)  │
│    • Config: config/yaml/dpo/dpo_eval.yaml                                  │
│    • Code: llm/dpo/eval/ & cli/dpo/eval.py                                  │
│    • CLI: python -m cli.dpo.eval                                            │
│    • Output: output/dpo/evaluations/benchmark_results.json                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Subsystem Documentation

1. [**DPO Data Platform Guide (`docs/dpo/DATA_PLATFORM.md`)**](file:///Users/engmare/personal-projects/crawler/docs/dpo/DATA_PLATFORM.md):
   * 20k Multi-Corpus Alignment Mixture across 4 Pillars (Directness, Formatting, Safety, Code Aesthetics)
   * Prompt SHA-256 Deduplication & Identical Response Filtering
   * Deterministic 90/10 Train-Val Splitting
   * Dataset Provenance Manifest Management

2. [**DPO Training Engine Guide (`docs/dpo/TRAINING.md`)**](file:///Users/engmare/personal-projects/crawler/docs/dpo/TRAINING.md):
   * Bradley-Terry Preference Loss & Implicit Reward Mechanics
   * Memory-Efficient Dual-Model Concatenated $2B$ Forward Pass
   * Prompt Loss Masking (`-100` prompt mask, `<eos>` retention)
   * Bitwise Reference Model Freezing (`requires_grad = False`)
   * Distributed Multi-GPU Scaling on 2x RTX 5090

3. [**DPO Evaluation Platform Guide (`docs/dpo/EVALUATION.md`)**](file:///Users/engmare/personal-projects/crawler/docs/dpo/EVALUATION.md):
   * Preference Accuracy & Win-Rate Benchmarking
   * Reward Margin Separation Metrics ($\hat{r}(y_w) - \hat{r}(y_l)$)
   * Policy Log-Probability Drift Tracking (`chosen_logprob_drift`)
   * Token-level Approximate KL Divergence Telemetry

---

## ⚡ Quick Start Commands

```bash
# 1. Build Production 20k DPO Dataset:
PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo/dpo_data.yaml

# 2. Inspect Dataset Samples:
PYTHONPATH=. python3 cli/dpo/data/inspect_dpo.py --file output/dpo/train.jsonl --num_samples 3

# 3. Train DPO Model (Distributed Multi-GPU):
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONPATH=. torchrun --nproc_per_node=2 -m cli.dpo.train.train_dpo --config config/yaml/dpo/dpo.yaml

# 4. Run Post-DPO Alignment Evaluation:
PYTHONPATH=. python3 cli/dpo/eval.py --config config/yaml/dpo/dpo_eval.yaml
```
