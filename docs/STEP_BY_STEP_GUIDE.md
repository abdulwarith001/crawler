# Step-by-Step Execution Guide: Full Data Pipeline & Model Training

This guide provides exact step-by-step shell commands, configuration options, verification checks, parameters, and execution order for running every stage of the modular AI Data Preparation Pipeline and PyTorch GPT Training Infrastructure.

---

## 📋 Environment Setup & Activation

Ensure you are in the workspace root directory with Python 3.12+ and Node.js installed:

```bash
# 1. Activate Python virtual environment
source .venv/bin/activate

# 2. Verify TypeScript test suite (113 test files / 281 tests)
npm test

# 3. Verify Python test suite (155 unit tests)
PYTHONPATH=. .venv/bin/pytest tests/
```

---

## 🚀 Part 1: Automated Data Preparation Pipeline (7 Stages)

You can run the entire 7-stage data preparation pipeline in sequence using one command:

```bash
# Run complete end-to-end pipeline:
npm run pipeline

# Or skip collection if raw data is already collected:
npm run pipeline -- --skip-collect
```

Or execute each pipeline stage manually in order:

---

### Stage 1: Collectors (Multi-Plugin Web Data Harvesting)

Collects raw data from GitHub, Documentation sites, Stack Overflow, and Wikipedia.

- **Configuration Files**: Central JSON files in `config/` (`github.json`, `documentation.json`, `stackoverflow.json`, `wikipedia.json`).
- **Commands**:
  ```bash
  npm run collect:github   # Collects configured GitHub repos
  npm run collect:doc      # Crawls configured Documentation site URLs
  npm run collect:stack    # Harvests questions & answers for configured StackOverflow tags
  npm run collect:wiki     # Crawls articles for configured Wikipedia seed topics
  ```
- **Output Directory**: `output/raw/{github|documentation|stackoverflow|wikipedia}`

---

### Stage 2: Extractors (Structure Parsing & Signal Extraction)

Extracts clean code blocks, section headers, tables, API references, Q&A blocks, and metadata from raw collected payloads.

- **Commands**:
  ```bash
  npm run extract:github
  npm run extract:doc
  npm run extract:stack
  npm run extract:wiki
  ```
- **Output Directory**: `output/extracted/{github|documentation|stackoverflow|wikipedia}`

---

### Stage 3: Transformers (Universal LLM Formatting)

Formats extracted data into standardized training documents featuring single-line `Key: Value` metadata headers, normalized sections, and `<|endofdoc|>` delimiters.

- **Commands**:
  ```bash
  npm run transform:github
  npm run transform:doc
  npm run transform:stack
  npm run transform:wiki
  ```
- **Output Directory**: `output/transformed/{github|documentation|stackoverflow|wikipedia}.jsonl`

---

### Stage 4: Validator (Quality Control & Compliance)

Enforces UTF-8 validity, schema rules, minimum content lengths, and plugin compliance.

- **Command**:
  ```bash
  npm run validate
  ```
- **Output Directory**: `output/validated/` (`*.jsonl` and `validation-report.json`)

---

### Stage 5: Deduplication Engine (Exact & Near-Duplicate Filtering)

Applies MinHash / LSH and SimHash algorithms to remove exact and near-duplicate documents across all sources.

- **Command**:
  ```bash
  npm run dedup
  ```
- **Output Directory**: `output/deduplicated/` (`deduplicated.jsonl` and `duplicates_removed.json`)

---

### Stage 6: Official Release Corpus Builder

Bundles deduplicated documents into the official release corpus with SHA-256 integrity hashing and statistics reports.

- **Command**:
  ```bash
  npm run build:corpus
  ```
- **Output Directory**: `output/corpus/` (`corpus.jsonl`, `manifest.json`, `statistics.json`)

---

### Stage 7: Dataset Splitter (Train / Validation / Test Generation)

Performs deterministic PRNG shuffling (`seed=42`) to create 90% train, 5% validation, and 5% test datasets in both JSONL and plain text formats.

- **Command**:
  ```bash
  npm run split:dataset
  ```
- **Output Directory**: `output/datasets/`
  ```text
  output/datasets/
  ├── jsonl/
  │   ├── train.jsonl
  │   ├── validation.jsonl
  │   └── test.jsonl
  └── txt/
      ├── train.txt
      ├── validation.txt
      └── test.txt
  ```

---

## 🚀 Part 2: Tokenization & Model Training Pipeline

Once `output/datasets/txt/train.txt` is generated, proceed to tokenization, encoding, training, and text generation.

---

### Step 8: Train BPE Tokenizer Engine (`train_tokenizer.py`)

Train a custom subword Byte Pair Encoding (BPE) tokenizer on your dataset:

```bash
PYTHONPATH=. .venv/bin/python train_tokenizer.py \
    --input output/datasets/txt/train.txt \
    --output models/v2_multisource/tokenizer \
    --vocab-size 32000 \
    --verbose \
    --stats
```

- **Saved Artifacts**: `models/v2_multisource/tokenizer/` (`vocab.json`, `merges.txt`, `tokenizer.json`, `metadata.json`).

---

### Step 9: Encode Corpus into Binary Datasets (`encode_corpus.py`)

Pre-tokenize the plain text corpus into zero-memory C-aligned binary files (`train.bin` & `validation.bin`) for high-speed PyTorch training:

```bash
PYTHONPATH=. .venv/bin/python encode_corpus.py \
    --corpus output/datasets/txt/train.txt \
    --tokenizer models/v2_multisource/tokenizer \
    --output data/v2_multisource \
    --train-split 0.95 \
    --seed 42 \
    --verbose \
    --stats
```

- **Saved Artifacts**: `data/v2_multisource/` (`train.bin`, `validation.bin`, `metadata.json`).

---

### Step 10: Train GPT Model (`train.py`)

Train a PyTorch GPT model checkpoint on your pre-tokenized binary dataset:

```bash
# Train Medium GPT Model (~350M parameters)
PYTHONPATH=. .venv/bin/python train.py \
    --preset medium \
    --dataset-dir data/v2_multisource \
    --checkpoint-dir checkpoints/v2_multisource \
    --epochs 5 \
    --batch-size 4 \
    --context-length 1024 \
    --gradient-accumulation-steps 8 \
    --learning-rate 3e-4
```

- **Saved Checkpoints**: `checkpoints/v2_multisource/best_checkpoint_medium.pt`.

---

### Step 11: Text Generation & Interactive Chat (`generate.py`)

Prompts your trained model interactively or via single command with streaming BPE decoding:

```bash
# 1. Interactive REPL Chat Mode:
PYTHONPATH=. .venv/bin/python generate.py \
    --checkpoint checkpoints/v2_multisource/best_checkpoint_medium.pt \
    --tokenizer models/v2_multisource/tokenizer

# 2. Single Prompt Mode:
PYTHONPATH=. .venv/bin/python generate.py \
    --checkpoint checkpoints/v2_multisource/best_checkpoint_medium.pt \
    --tokenizer models/v2_multisource/tokenizer \
    --prompt "Repository: abdulwarith001/always-secure\nPath: src/app/page.tsx\nLanguage: TypeScript\n\nCode:" \
    --max-new-tokens 150 \
    --temperature 0.7
```
