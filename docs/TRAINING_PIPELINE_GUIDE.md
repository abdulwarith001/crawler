# Simple Guide: AI Web Crawler & GPT Model Pipeline

This guide explains how to collect web data, process multi-source datasets, train your custom AI model, and generate text or code.

---

## 💡 Quick Overview of the Workflow

1. **Collect & Process Data**: Run the automated 7-stage data pipeline (`npm run pipeline`).
2. **Train Tokenizer**: Build a subword BPE dictionary from `output/datasets/txt/train.txt`.
3. **Encode Corpus**: Convert text into binary files (`data/train.bin`) for high-speed GPU training.
4. **Train AI Model**: Train a custom GPT model (`tiny`, `small`, `medium`, `large`).
5. **Generate & Chat**: Prompt your trained model interactively using `generate.py`.

---

## ⚡ Step 0: Setup Environment

Run these commands in your terminal:

```bash
# 1. Activate Python virtual environment
source .venv/bin/activate

# 2. Install Node.js dependencies
npm install
```

---

## 🕷️ Step 1: Run Full Data Pipeline

Run the automated 7-stage data pipeline to collect, extract, transform, validate, deduplicate, build the corpus, and split final datasets (`output/datasets/`):

### 1. Configure target seeds in `config/`:
- `config/github.json` (Target repositories)
- `config/documentation.json` (Documentation site URLs)
- `config/stackoverflow.json` (Target Stack Overflow tags)
- `config/wikipedia.json` (Seed topics)

### 2. Run the master pipeline command:
```bash
npm run pipeline
```
*Or skip collection if raw files are already downloaded:*
```bash
npm run pipeline -- --skip-collect
```

👉 *This pipeline outputs clean training datasets in `output/datasets/jsonl/` and `output/datasets/txt/train.txt`.*

---

## 🔤 Step 2: Train the Tokenizer

Train a subword dictionary (tokenizer) so the AI understands technical words, symbols, and code tokens:

```bash
PYTHONPATH=. .venv/bin/python train_tokenizer.py \
    --input output/datasets/txt/train.txt \
    --output models/v2_multisource/tokenizer \
    --vocab-size 32000
```

---

## 📦 Step 3: Convert Text for Fast AI Training

Convert the text file into zero-memory binary files (`data/v2_multisource/train.bin`):

```bash
PYTHONPATH=. .venv/bin/python encode_corpus.py \
    --corpus output/datasets/txt/train.txt \
    --tokenizer models/v2_multisource/tokenizer \
    --output data/v2_multisource
```

---

## 🧠 Step 4: Train Your AI Model

### Option A: Local Testing on Mac
Use this command for quick debugging or local testing:

```bash
PYTHONPATH=. .venv/bin/python train.py \
    --preset tiny \
    --dataset-dir data/v2_multisource \
    --checkpoint-dir checkpoints/v2_multisource \
    --epochs 1 \
    --batch-size 4 \
    --context-length 512
```

### Option B: High Quality Training on GPU / CUDA Server
Use this command for full-capacity medium GPT model training (~350M parameters):

```bash
PYTHONPATH=. .venv/bin/python train.py \
    --preset medium \
    --dataset-dir data/v2_multisource \
    --checkpoint-dir checkpoints/v2_multisource \
    --epochs 5 \
    --batch-size 4 \
    --context-length 1024 \
    --gradient-accumulation-steps 8
```

---

## 💬 Step 5: Talk to Your Trained Model

Launch the interactive terminal chat REPL:

```bash
PYTHONPATH=. .venv/bin/python generate.py \
    --checkpoint checkpoints/v2_multisource/best_checkpoint_medium.pt \
    --tokenizer models/v2_multisource/tokenizer
```

Or run a single prompt:

```bash
PYTHONPATH=. .venv/bin/python generate.py \
    --checkpoint checkpoints/v2_multisource/best_checkpoint_medium.pt \
    --tokenizer models/v2_multisource/tokenizer \
    --prompt "Repository: abdulwarith001/always-secure\nPath: src/app/page.tsx\nLanguage: TypeScript\n\nCode:" \
    --max-new-tokens 150 \
    --temperature 0.7
```
