# 🎓 Stage 2: Supervised Fine-Tuning (SFT) Platform for Nylon V1

Welcome to the **Nylon V1 Supervised Fine-Tuning (SFT)** suite. This subsystem transforms a pretrained base autoregressive language model into a helpful, resilient, and multi-turn conversational AI assistant named **Nylon V1** (created by Abdulwarith).

---

## 🏛️ Three-Pillar Subsystem Architecture

Stage 2 is cleanly partitioned into three dedicated subsystems:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. SFT DATA PLATFORM (Multi-Pillar Curation & Global Deduplication)         │
│    • Config: config/yaml/sft_data.yaml                                      │
│    • Code: llm/sft/data/ & cli/sft/data/                                    │
│    • CLI: python -m cli.sft.data.build_dataset                              │
│    • Output: output/sft/final/train.jsonl & validation.jsonl                │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. SFT MODEL TRAINER (Loss Masking & Neural Optimization)                   │
│    • Config: config/yaml/sft.yaml                                           │
│    • Code: llm/sft/train/ & cli/sft/train/                                  │
│    • CLI: python -m cli.sft.train.train_sft                                 │
│    • Output: checkpoints/sft/nylon_v1_final.pt                              │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. SFT EVALUATION PLATFORM (IFEval, Persona, Code Sandbox & Math)           │
│    • Config: config/yaml/sft_eval.yaml                                      │
│    • Code: llm/sft/eval/ & cli/sft/eval.py                                  │
│    • CLI: python -m cli.sft.eval                                            │
│    • Output: output/sft/evaluations/summary.json & EVALUATION_REPORT.md      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Subsystem Documentation

1. [**SFT Data Platform Guide (`docs/sft/DATA_PLATFORM.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/DATA_PLATFORM.md):
   * 4-Pillar Taxonomy (Coding 35%, Reasoning 30%, Conversation 25%, Constraints 10%)
   * Deterministic Synthetic Constraint Generation (4,500+ validator-gated records)
   * 80 Curated Nylon V1 Identity Q&As with Strict 3rd-Party Scrubber
   * Global Cross-Pillar Deduplication (`scope: "global"`) & Provenance Tracking
   * Multi-Method Benchmark Contamination Engine & Evaluation Isolation Guard
   * Dataset Contract Hard Invariant Validation

2. [**SFT Training Platform Guide (`docs/sft/TRAINING.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/TRAINING.md):
   * Dynamic Padding Collation & Batching ([`collate.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/collate.py))
   * Assistant-Only Loss Masking (`-100` prompt mask) ([`masking.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/masking.py))
   * Conversation Formatting & Vocab Compatibility ([`formatting.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/formatting.py))
   * PyTorch Dataset Pipeline ([`dataset.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/dataset.py))

3. [**SFT Evaluation Platform Guide (`docs/sft/EVALUATION.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/EVALUATION.md):
   * IFEval-Style Hard Constraint Adherence (JSON, YAML, word limits, lists)
   * Persona & Identity Integrity (Nylon V1, Abdulwarith attribution, zero competitor leakage)
   * Free-Form Sandboxed Code Execution (Pass@1 on HumanEval & MBPP)
   * Multi-Step Mathematical Reasoning (GSM8K `####` numeric matching)
   * Safety Refusal Precision & Base-vs-SFT Delta Tracking

---

## ⚡ Quick Start Commands

```bash
# 1. Build Production SFT Dataset (50k target):
python -m cli.sft.data.build_dataset --config config/yaml/sft_data.yaml --target 50000

# 2. Train SFT Model:
python -m cli.sft.train.train_sft --config config/yaml/sft.yaml

# 3. Run Post-SFT Evaluation:
python -m cli.sft.eval --config config/yaml/sft_eval.yaml

# 4. Interactive Chat REPL:
python -m cli.generate.chat --checkpoint checkpoints/sft/nylon_v1_final.pt
```
