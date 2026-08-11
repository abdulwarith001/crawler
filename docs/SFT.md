# Stage 2 Supervised Fine-Tuning (SFT) Architecture & Guide

This guide documents the Stage 2 Supervised Fine-Tuning (SFT) pipeline for converting our Stage 1 pre-trained base model into an instruction-following assistant.

---

## 1. Pipeline Overview

```
[Raw Datasets] (UltraChat, SlimOrca, CodeFeedback, OASST2, MetaMathQA)
      │
      ▼
[Dataset Adapters] ──► llm/sft/adapters/ (base, ultrachat, slimorca, codefeedback, oasst, metamath)
      │
      ▼
[Quality & Deduplication Engine] ──► llm/sft/quality.py, mixture.py (SHA-256 & MinHash LSH)
      │
      ▼
[Standardized JSONL Builder] ──► cli/sft/prepare_sft_dataset.py (writes sft_prepared.jsonl)
      │
      ▼
[Formatter & Loss Masking Engine] ──► llm/sft/formatting.py, masking.py (Assistant-only loss mask = -100)
      │
      ▼
[Binary SFT Encoder] ──► cli/sft/encode_sft_corpus.py (outputs sft_train.bin, sft_val.bin, sft_mask.bin)
      │
      ▼
[Visual Inspector] ──► cli/sft/inspect_sft_sample.py (verifies token vs -100 target alignment)
      │
      ▼
[PyTorch SFT Dataset & Trainer] ──► llm/sft/dataset.py, cli/sft/train_sft.py
      │
      ▼
[Evaluation & Interactive Chat REPL] ──► cli/sft/evaluate_sft.py, cli/sft/chat.py
```

---

## 2. Special Tokens & Chat Format Specification

The Stage 1 vocabulary (`models/v1/tokenizer`) is preserved without modification. Dedicated ChatML tokens (`<|im_start|>`, `<|im_end|>`) do **NOT** exist in the vocabulary and are **not** invented.

We use clean subword role headers:

```text
System: {system_prompt}   <-- OPTIONAL (Present in 20-30% of samples)

User: {user_prompt}       <-- REQUIRED (Target masked to -100)

Assistant: {assistant_response}<eos> <-- REQUIRED (Evaluated for Loss)
```

- `System:` ➔ ID `602`
- `User:` ➔ ID `693`
- `Assistant:` ➔ ID `3602`
- `<eos>` ➔ ID `3`

---

## 3. Assistant-Only Loss Masking

To ensure the model learns to **generate assistant responses** rather than reproducing user prompts or system messages:

- `System:` text & headers ➔ Target token ID set to **`-100`**
- `User:` text & headers ➔ Target token ID set to **`-100`**
- `Assistant:` header string (`"Assistant: "`) ➔ Target token ID set to **`-100`**
- `Assistant:` response text + `<eos>` ➔ Target token ID set to **actual token IDs**

Verify masking visually at any time:
```bash
PYTHONPATH=. .venv/bin/python cli/sft/inspect_sft_sample.py --fixture tests/fixtures/sft_tiny.jsonl --index 0
```

---

## 4. CLI Tools Reference

| Command | Purpose |
|:---|:---|
| `cli/sft/prepare_sft_dataset.py` | Adapts raw datasets, applies quality filters, deduplicates (SHA-256 + MinHash), and builds JSONL. |
| `cli/sft/encode_sft_corpus.py` | Encodes JSONL dataset into training-ready tensor structures with assistant-only loss masks. |
| `cli/sft/inspect_sft_sample.py` | Visual inspector verifying token-by-token alignment and `-100` loss masking. |
| `cli/sft/train_sft.py` | SFT training launcher initializing from Stage 1 checkpoint. |
| `cli/sft/evaluate_sft.py` | Benchmark evaluation suite comparing instruction-following capabilities across categories. |
| `cli/sft/chat.py` | Interactive streaming SFT Chat REPL. |

---

## 5. End-to-End Quickstart Instructions

### Step 1: Run Synthetic Fixture Smoke Test
```bash
PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py \
    --checkpoint checkpoints/v1_calibrated/checkpoint_medium_step_22000.pt \
    --dataset tests/fixtures/sft_tiny.jsonl \
    --steps 10 \
    --version v1_sft_smoke
```

### Step 2: Prepare Full SFT Dataset (20M Tokens Target)
```bash
PYTHONPATH=. .venv/bin/python cli/sft/prepare_sft_dataset.py \
    --output data/sft_prepared.jsonl \
    --target-tokens 20000000 \
    --ultrachat-ratio 0.20 \
    --slimorca-ratio 0.20 \
    --codefeedback-ratio 0.25 \
    --oasst-ratio 0.15 \
    --metamath-ratio 0.10
```

### Step 3: Run Full Stage 2 SFT Training
```bash
PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py \
    --checkpoint checkpoints/v1_calibrated/checkpoint_medium_step_22000.pt \
    --dataset data/sft_prepared.jsonl \
    --preset medium \
    --epochs 1 \
    --learning-rate 2e-5 \
    --version v1_sft
```

### Step 4: Interactive Chat & Evaluation
```bash
# Run benchmark evaluation
PYTHONPATH=. .venv/bin/python cli/sft/evaluate_sft.py --checkpoint checkpoints/v1_sft/best_checkpoint_medium.pt

# Launch streaming REPL
PYTHONPATH=. .venv/bin/python cli/sft/chat.py --checkpoint checkpoints/v1_sft/best_checkpoint_medium.pt
```
