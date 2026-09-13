# 🎓 Stage 2: Supervised Fine-Tuning (SFT) Platform for Nylon V1

Welcome to the **Nylon V1 Supervised Fine-Tuning (SFT)** suite. This subsystem transforms a pretrained base autoregressive language model into a helpful, resilient, and multi-turn conversational AI assistant named **Nylon V1** (created by Abdulwarith).

---

## 🏛️ Three-Pillar Subsystem Architecture

Stage 2 is cleanly partitioned into three dedicated subsystems:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. SFT DATA PLATFORM (5-Pillar Curation & Global Deduplication)             │
│    • Config: config/yaml/sft/sft_data.yaml                                  │
│    • Code: llm/sft/data/ & cli/sft/data/                                    │
│    • CLI: python -m cli.sft.data.build_dataset                              │
│    • Output: output/sft/final/train.jsonl (57k) & validation.jsonl (3k)     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. SFT MODEL TRAINER (Loss Masking & Multi-GPU DDP Training)                │
│    • Config: config/yaml/sft/sft.yaml                                       │
│    • Code: llm/sft/train/ & cli/sft/train/                                  │
│    • CLI: python -m cli.sft.train.train_sft                                 │
│    • Output: checkpoints/sft/checkpoint_step_final.pt                       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. SFT EVALUATION PLATFORM (5-Pillar Weighted Capability & Safety Audits)   │
│    • Config: config/yaml/sft/sft_eval.yaml                                  │
│    • Code: llm/sft/eval/ & cli/sft/eval.py                                  │
│    • CLI: python -m cli.sft.eval                                            │
│    • Output: evaluations/sft/summary.json & EVALUATION_REPORT.md             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Subsystem Documentation

1. [**SFT Data Platform Guide (`docs/sft/DATA_PLATFORM.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/DATA_PLATFORM.md):
   * 5-Pillar Taxonomy (Conversation 39%, Tools 25%, Code 15%, Reasoning 15%, Constraints 6%)
   * Global cross-pillar deduplication (`scope: "global"`) & provenance tracking
   * Dataset contract invariant validation (turn alternation, non-empty content, ID uniqueness)
   * 60,000 target samples (57,000 train / 3,000 validation)

2. [**SFT Training Platform Guide (`docs/sft/TRAINING.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/TRAINING.md):
   * Document-isolated sequence packing ([`packing.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/packing.py)) with 4D causal block masks
   * Assistant-only loss masking (`-100` prompt mask) ([`masking.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/masking.py))
   * Autoregressive next-token label shifting (`shift_labels=True`)
   * Conversation formatting & tokenizer vocabulary compatibility ([`formatting.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/formatting.py))

3. [**SFT Evaluation Platform Guide (`docs/sft/EVALUATION.md`)**](file:///Users/engmare/personal-projects/crawler/docs/sft/EVALUATION.md):
   * Weighted 5-Pillar Capability Score ($0.25 \times \text{Tools} + 0.39 \times \text{Conv} + 0.15 \times \text{Code} + 0.15 \times \text{Reason} + 0.06 \times \text{Constraints}$)
   * Decision-based tool calling evaluation & multi-turn `<|tool_response|>` synthesis
   * Multi-turn conversational depth (context retention, context correction, and role boundary discipline)
   * Sandboxed Pass@1 code execution with granular failure classification
   * Strict hierarchical GSM8K math reasoning extraction
   * Self-contained IFEval constraint validation & auxiliary safety / persona audits
   * Cross-stage regression history tracking (`regression_history.json`)

---

## ⚡ Quick Start Commands

```bash
# 1. Build Production SFT Dataset (60k samples):
python3 -m cli.sft.data.build_dataset --config config/yaml/sft/sft_data.yaml

# 2. Back Up Final SFT Dataset to Hugging Face:
python3 backup/backup.py --paths output/sft/final

# 3. Train SFT Model (Remote / Cloud GPU):
python3 -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml

# 4. Run Post-SFT Multi-Pillar Evaluation:
python3 -m cli.sft.eval --config config/yaml/sft/sft_eval.yaml

# 5. Rapid Local Smoke Test (Zero-GPU dry run):
python3 -m cli.sft.eval --dry-run --limit 5

# 6. Interactive Chat REPL:
python3 -m cli.generate.chat --checkpoint checkpoints/sft/checkpoint_step_final.pt
```
