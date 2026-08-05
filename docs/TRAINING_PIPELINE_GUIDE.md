# Simple Guide: AI Web Crawler & GPT Model Pipeline

This guide explains how to crawl websites, process data, train your custom AI model, and generate text or code.

---

## 💡 Quick Overview of the 4 Steps

1. **Crawl**: Scrape web articles into text files.
2. **Encode**: Convert text files into numbers the AI reads fast.
3. **Train**: Teach your AI model patterns from the data.
4. **Generate**: Prompt your trained AI model to write text or code.

---

## ⚡ Step 0: Setup Environment

Run this once in your terminal to set up Python and Node.js:

```bash
# 1. Activate Python
source .venv/bin/activate

# 2. Install dependencies
npm install
```

---

## 🕷️ Step 1: Run Full Data Pipeline

Run the automated data pipeline to crawl websites, extract structured articles, clean the text, and generate the final corpus file (`output/dev-to.corpus.txt`).

### 1. Add your website links in `src/index.ts`:
```typescript
const crawler = new WebCrawler({
  seedUrls: [
    'https://dev.to/t/react',
    'https://react.dev/blog',
    'https://medium.com/tag/typescript'
  ],
  maxPages: 500,
});
```

### 2. Run the pipeline command:
```bash
npm run pipeline
```
👉 *This command automatically crawls, extracts, cleans, and outputs your plain text corpus file (`output/dev-to.corpus.txt`).*

---

## 🔤 Step 3: Train the Tokenizer

Train a subword dictionary (tokenizer) so the AI recognizes words and code symbols:

```bash
PYTHONPATH=. .venv/bin/python train_tokenizer.py \
    --corpus output/dev-to.corpus.txt \
    --output models/tokenizer \
    --vocab-size 32000
```

---

## 📦 Step 4: Convert Text for AI Training

Convert the text file into binary files (`data/train.bin`) so training runs fast:

```bash
PYTHONPATH=. .venv/bin/python encode_corpus.py \
    --corpus output/dev-to.corpus.txt \
    --tokenizer models/tokenizer \
    --output data
```

---

## 🧠 Step 5: Train Your AI Model

### Option A: Train on your Mac (M1 / M2 / M3)
Use this command to train safely on your Mac without running out of RAM:

```bash
PYTHONPATH=. .venv/bin/python train.py \
    --preset tiny \
    --dataset-dir data \
    --epochs 1 \
    --batch-size 4 \
    --context-length 512 \
    --gradient-accumulation-steps 16
```

### Option B: Train on a Cloud GPU (RunPod A40 / RTX 4090)
Use this command on a rented GPU for maximum speed and quality (takes 15–20 minutes):

```bash
PYTHONPATH=. .venv/bin/python train.py \
    --preset small \
    --dataset-dir data \
    --epochs 5 \
    --batch-size 64 \
    --context-length 1024 \
    --gradient-accumulation-steps 2
```

---

## 💬 Step 6: Test & Prompt Your AI Model

Once training finishes, talk to your model in real time:

### Interactive Chat Mode:
```bash
PYTHONPATH=. .venv/bin/python generate.py --checkpoint checkpoints/best_checkpoint_tiny.pt
```

### Quick Single Prompt:
```bash
PYTHONPATH=. .venv/bin/python generate.py \
    --checkpoint checkpoints/best_checkpoint_tiny.pt \
    --prompt "def parse_json(data):" \
    --temperature 0.3
```
