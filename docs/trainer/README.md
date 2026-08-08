# 🧠 Custom GPT Model Training Engine Documentation

This directory contains the documentation for training, evaluating, and running inference on custom GPT language models built from scratch using PyTorch.

---

## 📚 Documentation Index

| Document | Purpose & Description |
|:---------|:----------------------|
| [TRAINING_GUIDE.md](TRAINING_GUIDE.md) | **4-Step Detailed Training Manual**: Complete guide for tokenizer training, streaming binary encoding, GPT training, and text generation/REPL, including all CLI arguments, types, defaults, and usage. |
| [MODEL_FINDINGS.md](MODEL_FINDINGS.md) | **Data Quality & Model Training Findings**: Empirical results, loss curves, vocabulary distribution analysis, and dataset quality recommendations. |

---

## ⚡ The 4 Training Steps Overview

```
┌─────────────────────────┐
│ 1. Train Tokenizer      │  python3 train_tokenizer.py -i output/corpus/train.jsonl -v 32000 -o models/tokenizer
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 2. Encode Corpus        │  python3 encode_corpus.py -c output/corpus/train.jsonl -t models/tokenizer -o data
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 3. Train GPT Model      │  python3 train.py --preset small --epochs 5 --batch-size 8 --context-length 512
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 4. Inference / REPL     │  python3 generate.py --checkpoint checkpoints/best_checkpoint.pt --tokenizer models/tokenizer
└─────────────────────────┘
```
