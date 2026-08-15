# Stage 2 Supervised Fine-Tuning (SFT) Architecture & Production Guide

This guide documents the Stage 2 Supervised Fine-Tuning (SFT) pipeline for converting our Stage 1 pre-trained base model into a high-performing instruction-following assistant.

---

## 1. Pipeline Overview

```text
[Stack Overflow API v2.3 / Real Technical Sources]
      │
      ▼ (npm run export:sft)
[TypeScript SFT Data Pipeline] ──► src/sft/ (normalizer.ts, filter.ts, dedup.ts, exporter.ts)
      │
      ▼
[Curated SFT JSONL Output] ──► data/sft_prepared.jsonl (sft/raw/, sft/curated/, sft/preview.jsonl)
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

## 2. Real Technical Sources & Curation

We use real-world technical sources (starting with Stack Overflow) to teach technical reasoning, code debugging, troubleshooting, and explanations:

| Source | Collection Command | Normalizer / Filter | Target Output File |
| :--- | :--- | :--- | :--- |
| **Stack Overflow** | `npm run export:sft` | `src/sft/normalizer.ts`, `src/sft/filter.ts` | `data/sft_prepared.jsonl` |

---

## 3. How to Obtain and Prepare the SFT Dataset

Data acquisition is managed by the TypeScript pipeline.

### Command to Collect & Prepare the SFT Dataset:
```bash
npm run export:sft
```

What this command does:
1. Queries Stack Overflow API v2.3 for top technical Q&As.
2. Converts raw HTML into clean Markdown while preserving triple-backtick (```) code blocks and original human answers.
3. Applies deterministic quality filtering (accepted answers or score $\ge 2$, minimum length requirements, rejection of link-only/spam answers).
4. Runs exact SHA-256 and normalized string hash deduplication.
5. Writes the curated dataset directly to `data/sft_prepared.jsonl`.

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
- `Assistant:` response text + `<eos>` ➔ Evaluated for loss computation.

---

## 6. End-to-End Execution Commands

### 1. Generate SFT Dataset (TypeScript)
```bash
npm run export:sft
```

### 2. Encode Dataset into PyTorch Tensors (Python)
```bash
PYTHONPATH=. .venv/bin/python cli/sft/encode_sft_corpus.py --input data/sft_prepared.jsonl --output-dir data/sft
```

### 3. Run SFT Training (Python)
```bash
PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py --config config/yaml/sft.yaml
```

### 4. Interactive Chat REPL (Python)
```bash
PYTHONPATH=. .venv/bin/python cli/sft/chat.py
```
