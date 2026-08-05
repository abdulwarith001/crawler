# Step-by-Step Execution Guide: Running the Pipeline from Scratch

This guide provides exact step-by-step shell commands, python scripts, verification checks, parameters, and code examples for running every stage of the AI Data & DataLoader Infrastructure.

---

## 📋 Prerequisites & Environment Setup

Ensure you are in the workspace root directory (`/Users/engmare/personal-projects/crawler`) with Python 3.12+ and Node.js installed:

```bash
# 1. Activate Python virtual environment
source .venv/bin/activate

# 2. Verify installed packages (pytest, numpy, torch)
PYTHONPATH=. .venv/bin/pytest tests/
```

---

## 🚀 Step 1: Web Crawling & Corpus Extraction (TypeScript / Node.js)

Extract raw technical articles and tutorials from web sources into structured JSON lines.

### Command:
```bash
npm run dev
```

### Expected Output:
Generates raw extracted articles in `output/articles.jsonl`.

---

## 🚀 Step 2: Build Plain Text Corpus (`corpusBuilder.ts`)

Format extracted JSON document records into a single consolidated plain text corpus file (`output/dev-to.corpus.txt`).

### Command:
```bash
npx tsx src/corpus/corpusBuilder.ts
```

### Output File:
* `output/dev-to.corpus.txt` (~457 MB text corpus, 867,688 lines).

---

## 🚀 Step 3: Train BPE Tokenizer Engine (`train_tokenizer.py`)

Train a custom Byte Pair Encoding (BPE) subword tokenizer model from scratch on `output/dev-to.corpus.txt` with a 32,000 vocabulary size.

### Command:
```bash
PYTHONPATH=. .venv/bin/python train_tokenizer.py \
    --corpus output/dev-to.corpus.txt \
    --output models/tokenizer \
    --vocab-size 32000 \
    --min-frequency 2 \
    --verbose
```

### Output Directory (`models/tokenizer/`):
- `models/tokenizer/tokenizer.json` (Full tokenizer config & state)
- `models/tokenizer/vocab.json` (32,000 token ID mapping dictionary)
- `models/tokenizer/merges.txt` (31,739 BPE subword merge pairs)
- `models/tokenizer/metadata.json` (Training statistics & compression ratios)

---

## 🚀 Step 4: Interactive Tokenizer Testing (`test_tokenizer.py`)

Interactively test subword tokenization, encoding, decoding, and compression ratios in a terminal REPL:

### Command:
```bash
PYTHONPATH=. .venv/bin/python test_tokenizer.py
```

### Interactive Example:
```text
Tokenizer> def hello_world(): return useState(0)

======================================================================
INPUT TEXT: 'def hello_world(): return useState(0)'
======================================================================
Stats      : 39 Characters | 10 Tokens | Compression Ratio: 3.9 chars/token
Token IDs  : [780, 429, 63, 7397, 832, 2582, 9779, 2645, 1371, 3]
----------------------------------------------------------------------
✓ Verification SUCCESS: Decoded text matches original input 100%!
======================================================================
```

---

## 🚀 Step 5: Encode Corpus into Binary Datasets (`encode_corpus.py`)

Convert raw text into zero-memory binary token files (`data/train.bin` & `data/validation.bin`) packed as C-aligned `uint16` integers with deterministic train/validation splitting (`--seed 42`).

### Command:
```bash
PYTHONPATH=. .venv/bin/python encode_corpus.py \
    --corpus output/dev-to.corpus.txt \
    --tokenizer models/tokenizer \
    --output data \
    --train-split 0.95 \
    --seed 42 \
    --verbose \
    --stats
```

### Output Report & Files (`data/`):
* `data/train.bin` (323.28 MB, 169,492,881 training tokens)
* `data/validation.bin` (17.03 MB, 8,927,496 validation tokens)
* `data/metadata.json` (SHA-256 checksums & token stats)

---

## 🚀 Step 6: Inspect GPT Dataset (`inspect_dataset.py`)

Memory-map `data/train.bin` using `np.memmap` and inspect auto-regressive shifted target sequence pairs ($x$ and $y$):

### Command:
```bash
PYTHONPATH=. .venv/bin/python inspect_dataset.py \
    --dataset data/train.bin \
    --metadata data/metadata.json \
    --context-length 512 \
    --samples 2 \
    --tokenizer models/tokenizer \
    --decode
```

### Output Report:
```text
==================================================
                GPT DATASET REPORT                
==================================================
Dataset Path        : data/train.bin
Vocabulary Size     : 32,000
Datatype (dtype)    : uint16
Context Length (L)  : 512
Stride Step (S)     : 512
Total Dataset Tokens: 169,492,881
Total Samples       : 331,040
Estimated Batches/Ep: 10,345 (batch_size=32)
Binary File Size    : 323.28 MB
Memory Footprint    : 0.05 MB (O(1) np.memmap)
==================================================
```

---

## 🚀 Step 7: Inspect & Benchmark GPT DataLoader (`inspect_dataloader.py`)

Inspect PyTorch mini-batches, test hardware acceleration (`mps` on Apple Silicon / `cuda` on NVIDIA GPUs), and run throughput performance benchmarks:

### Command:
```bash
PYTHONPATH=. .venv/bin/python inspect_dataloader.py \
    --dataset data \
    --batch-size 32 \
    --context-length 512 \
    --batches 2 \
    --device auto \
    --tokenizer models/tokenizer \
    --decode \
    --benchmark
```

### Benchmark Results:
```text
==================================================
           DATALOADER BENCHMARK REPORT            
==================================================
Batches Processed   : 50
Total Tokens        : 819,200
Elapsed Time        : 0.266 sec
Batches / Second    : 187.65
Samples / Second    : 6,004.85
Tokens / Second     : 3,074,482.64 (3.07 Million tokens/sec!)
Avg Batch Latency   : 5.27 ms
Peak RAM Footprint  : 219.2 MB
==================================================
```

---

## 🚀 Step 8: Programmatic Python Usage in Training Scripts

To use the DataLoader inside your Python model training script:

```python
import torch
from llm.dataloader import GPTDataModule, DevicePrefetcher, TrainingConfig

# 1. Initialize Training Config
config = TrainingConfig(
    batch_size=32,
    context_length=512,
    num_workers=4,
    seed=42,
    device="auto", # Resolves to 'mps' or 'cuda'
)

# 2. Instantiate DataModule
with GPTDataModule(dataset_dir="data", config=config) as data_module:
    train_loader = data_module.train_dataloader()
    prefetcher = DevicePrefetcher(loader=train_loader, device=config.resolved_device)

    # 3. Training Loop
    for epoch in range(5):
        train_loader.set_epoch(epoch)
        
        for step, batch in enumerate(prefetcher):
            x = batch.input_ids # Shape: [32, 512], Device: mps:0 / cuda:0
            y = batch.labels    # Shape: [32, 512], Device: mps:0 / cuda:0
            
            # Pass to model forward pass:
            # logits = model(x)
            # loss = torch.nn.functional.cross_entropy(logits.view(-1, 32000), y.view(-1))
            # loss.backward()
            # optimizer.step()
```

---

## 🧪 Step 9: Run Full Automated Test Suite

To run all 58 unit & integration tests across all modules:

```bash
PYTHONPATH=. .venv/bin/pytest tests/
```

**Expected Result**: `58 passed in 2.05s`
