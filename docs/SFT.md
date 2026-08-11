# Stage 2 Supervised Fine-Tuning (SFT) Architecture & Production Guide

This guide documents the Stage 2 Supervised Fine-Tuning (SFT) pipeline for converting our Stage 1 pre-trained base model into a high-performing instruction-following assistant.

---

## 1. Pipeline Overview

```text
[Hugging Face Hub] (UltraChat, SlimOrca, CodeFeedback, OASST1, MetaMathQA)
      │
      ▼ (cli/sft/prepare_sft_dataset.py --download-raw)
[Raw Datasets] ──► data/raw_sft/ (ultrachat.jsonl, slimorca.jsonl, codefeedback.jsonl, oasst.jsonl, metamath.jsonl)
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
[Binary/Tensor SFT Encoder] ──► cli/sft/encode_sft_corpus.py (outputs sft_train.json, sft_val.json, metadata.json)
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

## 2. Real Open-Source Datasets & Mixture Ratios

We use 5 curated real-world open-source datasets from Hugging Face Hub to balance general conversation, multi-turn reasoning, programming code feedback, instruction following, and mathematical step-by-step problem solving:

| Dataset Source | Hugging Face Repo ID | File Name | Target Mixture Ratio | Target Tokens (20M Total) |
| :--- | :--- | :--- | :--- | :--- |
| **UltraChat 200k** | `HuggingFaceH4/ultrachat_200k` | `train_sft.jsonl` | **20%** | 4,000,000 |
| **SlimOrca** | `Open-Orca/SlimOrca` | `slimorca.json` | **20%** | 4,000,000 |
| **CodeFeedback** | `m-a-p/CodeFeedback-Filtered-Instruction` | `codefeedback.jsonl` | **25%** | 5,000,000 |
| **OASST1** | `OpenAssistant/oasst1` | `2023-04-12.oasst.all.trees.jsonl` | **15%** | 3,000,000 |
| **MetaMathQA** | `meta-math/MetaMathQA` | `MetaMath.json` | **10%** | 2,000,000 |

---

## 3. How to Obtain the Real SFT Datasets

You do **not** need to manually download or format files. We provide an automated downloader built directly into the preparation CLI.

### Command to Download Real Datasets from Hugging Face:
```bash
PYTHONPATH=. .venv/bin/python cli/sft/prepare_sft_dataset.py --download-raw
```

What this command does:
1. Connects to Hugging Face Hub.
2. Downloads `ultrachat_200k`, `SlimOrca`, `CodeFeedback`, `OASST1`, and `MetaMathQA`.
3. Converts JSON arrays to JSONL files where necessary.
4. Places all 5 raw dataset files into `data/raw_sft/`.

---

## 4. Special Tokens & Chat Format Specification

The Stage 1 vocabulary (`models/v1/tokenizer`) is preserved without modification. Dedicated ChatML special tokens (`<|im_start|>`, `<|im_end|>`) do **NOT** exist in the Stage 1 vocabulary and are **not** invented.

We use clean subword role headers:

```text
System: {system_prompt}   <-- OPTIONAL (Present in 20-30% of samples)

User: {user_prompt}       <-- REQUIRED (Target masked to -100)

Assistant: {assistant_response}<eos> <-- REQUIRED (Evaluated for Loss)
```

- `System:` ➔ Token ID `602`
- `User:` ➔ Token ID `693`
- `Assistant:` ➔ Token ID `3602`
- `<eos>` ➔ Token ID `3`

---

## 5. Assistant-Only Loss Masking

To ensure the model learns to **generate assistant responses** rather than reproducing user prompts or system messages:

- `System:` text & headers ➔ Target token ID set to **`-100`**
- `User:` text & headers ➔ Target token ID set to **`-100`**
- `Assistant:` header string (`"Assistant: "`) ➔ Target token ID set to **`-100`**
- `Assistant:` response text + `<eos>` ➔ Target token ID set to **actual target token IDs**

Verify loss masking visually at any time:
```bash
PYTHONPATH=. .venv/bin/python cli/sft/inspect_sft_sample.py --fixture tests/fixtures/sft_tiny.jsonl --index 0
```

---

## 6. End-to-End Execution Guide

### Step 1: Download Real SFT Datasets from Hugging Face
```bash
PYTHONPATH=. .venv/bin/python cli/sft/prepare_sft_dataset.py --download-raw
```

### Step 2: Prepare & Filter SFT Dataset (20M Tokens Target)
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

### Step 3: Encode SFT JSONL into Training Tensors
```bash
PYTHONPATH=. .venv/bin/python cli/sft/encode_sft_corpus.py \
    --input data/sft_prepared.jsonl \
    --output-dir data/sft \
    --val-split 0.05 \
    --seed 42
```

### Step 4: Run Full Stage 2 SFT Training
```bash
PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py \
    --checkpoint checkpoints/v1_calibrated/checkpoint_medium_final.pt \
    --dataset data/sft/sft_train.json \
    --val-dataset data/sft/sft_val.json \
    --preset medium \
    --epochs 1 \
    --learning-rate 2e-5 \
    --version v1_sft
```

### Step 5: Benchmark Evaluation & Interactive Chat REPL
```bash
# Run benchmark evaluation
PYTHONPATH=. .venv/bin/python cli/sft/evaluate_sft.py --checkpoint checkpoints/v1_sft/best_checkpoint_medium.pt

# Launch interactive streaming chat REPL
PYTHONPATH=. .venv/bin/python cli/sft/chat.py --checkpoint checkpoints/v1_sft/best_checkpoint_medium.pt
```
