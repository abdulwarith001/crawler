# 🧠 Complete GPT Model Training Manual

This document provides a detailed breakdown of the **4 core steps** for training a custom Byte-Pair Encoding (BPE) tokenizer and PyTorch GPT model from the Dataset Splitter output (`output/datasets/txt/train.txt`), along with complete CLI argument references for each script.

> **Prerequisite**: Run the full 7-stage data pipeline first (`npm run pipeline`) to produce the split datasets in `output/datasets/`.

---

## 🗺️ Training Overview Flow

```
┌─────────────────────────┐
│ 1. Train Tokenizer      │  train_tokenizer.py
│ (Build BPE Vocab)       │  Input: output/datasets/txt/train.txt ──> Output: models/tokenizer/
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 2. Encode Corpus        │  encode_corpus.py
│ (Text ──> uint16 binary)│  Input: output/datasets/txt/train.txt + tokenizer ──> Output: data/train.bin, validation.bin
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 3. Train GPT Model      │  train.py
│ (Autoregressive LM)     │  Input: data/*.bin ──> Output: checkpoints/*.pt
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│ 4. Inference / REPL     │  generate.py
│ (Sampling & Chat)       │  Input: checkpoint + tokenizer ──> Output: Streaming Text
└─────────────────────────┘
```

---

## Step 1: Train Tokenizer (`train_tokenizer.py`)

### Description
Reads the split training text from the Dataset Splitter (`output/datasets/txt/train.txt`), normalizes the Unicode characters, applies pre-tokenization regex splitters, computes byte-pair frequencies, and iteratively learns subword merge rules up to your target vocabulary size (`--vocab-size`).

### Output Artifacts
Saved in `--output` directory (default: `models/tokenizer/`):
- `tokenizer.json`: Master tokenizer state & configuration.
- `vocab.json`: Token string to integer ID mapping.
- `merges.txt`: BPE subword pair merge priorities.
- `metadata.json`: Timestamp, corpus size, and config metadata.
- `tokenizer.stats.json`: Corpus tokenization statistics.

### Command Syntax & Invocation Examples
```bash
# Basic Training
PYTHONPATH=. python3 train_tokenizer.py \
    --input output/datasets/txt/train.txt \
    --vocab-size 32000 \
    --output models/tokenizer

# Verbose Mode with Detailed Statistics Summary
PYTHONPATH=. python3 train_tokenizer.py \
    -i output/datasets/txt/train.txt \
    -v 32000 \
    -o models/tokenizer \
    --verbose \
    --stats
```

### Complete Argument Reference

| Argument | Short | Type | Default | Description |
|:---------|:------|:-----|:--------|:------------|
| `--input` | `-i` | `str` | `output/datasets/txt/train.txt` | Path to raw text or JSONL input corpus file (output of Dataset Splitter). |
| `--output` | `-o` | `str` | `models/tokenizer` | Directory path where tokenizer artifacts will be saved. |
| `--vocab-size` | `-v` | `int` | `32000` | Target vocabulary size (e.g. 32000 for standard LLaMA/GPT style). |
| `--lowercase` | - | `flag` | `False` | Converts all corpus text to lowercase during Unicode NFKC normalization. |
| `--verbose` | - | `flag` | `False` | Enables detailed logging of BPE merge operations during training. |
| `--stats` | - | `flag` | `False` | Prints corpus tokenization and vocabulary statistics report upon completion. |

---

## Step 2: Stream Encode Corpus (`encode_corpus.py`)

### Description
Takes pre-split dataset text files (`output/datasets/txt/train.txt`, `validation.txt`, `test.txt`) and converts them directly into zero-memory-footprint binary token streams (`train.bin`, `validation.bin`, `test.bin`). It uses memory-mapped `uint16` / `uint32` arrays, allowing multi-gigabyte corpora to be trained efficiently without exceeding system RAM.

### Output Artifacts
Saved in `--output` directory (default: `data/`):
- `train.bin`: Binary array of token IDs for training split.
- `validation.bin`: Binary array of token IDs for validation split.
- `test.bin`: Binary array of token IDs for test split (if test file exists).
- `metadata.json`: SHA-256 checksums, total token count, dtype, vocabulary size.

### Command Syntax & Invocation Examples

#### Option A: Pre-Split Dataset Encoding (Recommended)
When using pre-split files from `npm run split:dataset`:
```bash
# Point to dataset directory (or omit --corpus to auto-detect output/datasets/txt/):
PYTHONPATH=. python3 encode_corpus.py \
    --corpus output/datasets/txt \
    --tokenizer models/tokenizer \
    --output data \
    --verbose \
    --stats

# Or point directly to specific train file:
PYTHONPATH=. python3 encode_corpus.py \
    --corpus output/datasets/txt/train.txt \
    --tokenizer models/tokenizer \
    --output data \
    --verbose \
    --stats
```

#### Option B: Single Un-Split Corpus File
When starting from a single un-split corpus file:
```bash
PYTHONPATH=. python3 encode_corpus.py \
    --corpus output/corpus/corpus.jsonl \
    --tokenizer models/tokenizer \
    --output data \
    --train-split 0.95 \
    --verbose \
    --stats
```

### Complete Argument Reference

| Argument | Short | Type | Default | Description |
|:---------|:------|:-----|:--------|:------------|
| `--corpus` | `-c` | `str` | `None` | Directory path (e.g. `output/datasets/txt`) or specific file path (e.g. `output/datasets/txt/train.txt`). Defaults to `output/datasets/txt/` if omitted. |
| `--tokenizer` | `-t` | `str` | `models/tokenizer` | Path to trained tokenizer directory containing `tokenizer.json`. |
| `--output` | `-o` | `str` | `data` | Output directory where binary files (`train.bin`, `validation.bin`, `test.bin`) will be saved. |
| `--train-split` | - | `float` | `0.95` | Fraction of documents assigned to training split (only used when encoding a single un-split corpus file). |
| `--seed` | - | `int` | `42` | Random seed for deterministic train/val splitting. |
| `--verbose` | - | `flag` | `False` | Displays streaming throughput logs (`tokens/sec`, RAM consumption). |
| `--stats` | - | `flag` | `False` | Prints full Corpus Encoder Report (token counts, compression ratio) at the end. |

---

## Step 3: Train GPT Model (`train.py`)

### Description
Instantiates your custom PyTorch GPT model and trains it autoregressively (next-token prediction) on the binary dataset using cross-entropy loss, AdamW optimizer, cosine learning rate scheduling, and automatic periodic checkpointing.

### Output Artifacts
Saved in versioned subdirectory under `--checkpoint-dir` (default: `checkpoints/v1/`, `checkpoints/v2/`, etc.):
- `best_checkpoint_{preset}.pt`: Checkpoint with lowest validation loss.
- `checkpoint_{preset}_step_{step}.pt`: Periodic state snapshots.
- `checkpoint_{preset}_final.pt`: Final model checkpoint.
- `model_manifest.json`: Complete model manifest containing architecture, parameter counts, dataset hashes, hardware, and training results.

### Command Syntax & Invocation Examples

#### Option A: Fast Local Testing (Mac M1/M2/M3 or CPU)
```bash
PYTHONPATH=. python3 train.py \
    --preset tiny \
    --dataset-dir data \
    --checkpoint-dir checkpoints \
    --epochs 3 \
    --batch-size 4 \
    --context-length 512
```

#### Option B: Full GPU / CUDA Pre-training (RunPod / Cloud Server)
```bash
# Running in foreground (keep terminal window open):
PYTHONPATH=. python3 train.py \
    --preset medium \
    --dataset-dir data/v1 \
    --checkpoint-dir checkpoints \
    --version v1 \
    --epochs 5 \
    --batch-size 4 \
    --gradient-accumulation-steps 8 \
    --learning-rate 3e-4
```

#### Option C: Persistent Cloud Background Execution (`tmux` or `nohup`)
Closing a browser or terminal tab kills foreground processes. Run inside `tmux` or `nohup` so training continues uninterrupted:
```bash
# Recommended: tmux
tmux new -s train
PYTHONPATH=. python3 train.py --preset medium --dataset-dir data/v1 --checkpoint-dir checkpoints --epochs 5 --batch-size 4 --gradient-accumulation-steps 8
# Detach: Press Ctrl+B then D. Re-attach later: tmux attach -t train

# Alternative: nohup
PYTHONPATH=. nohup python3 train.py --preset medium --dataset-dir data/v1 --checkpoint-dir checkpoints --epochs 5 --batch-size 4 --gradient-accumulation-steps 8 > training.log 2>&1 &
tail -f training.log
```

#### Option D: Resuming Training from a Checkpoint (`--resume-checkpoint`)
If training is interrupted, resume seamlessly from any saved step checkpoint without losing optimizer or learning rate state:
```bash
PYTHONPATH=. python3 train.py \
    --preset medium \
    --dataset-dir data/v1 \
    --checkpoint-dir checkpoints \
    --version v1 \
    --epochs 5 \
    --batch-size 4 \
    --gradient-accumulation-steps 8 \
    --resume-checkpoint checkpoints/v1/checkpoint_medium_step_15000.pt
```

### Available Architecture Presets

| Preset | Layers | Heads | Embedding Dim | MLP Hidden Dim | Parameter Count |
|:-------|:-------|:------|:--------------|:---------------|:----------------|
| `tiny` | 6 | 6 | 384 | 1536 | ~15M (Fast local testing) |
| `small` | 12 | 12 | 768 | 3072 | ~124M (GPT-2 Small equivalent) |
| `medium` / `base` | 24 | 16 | 1024 | 4096 | ~350M (GPT-2 Medium equivalent) |
| `large` | 36 | 20 | 1280 | 5120 | ~774M (GPT-2 Large equivalent) |

### Command Options Reference

| Option | Flag | Type | Default | Description |
|:---|:---|:---|:---|:---|
| `--preset` | `-p` | `str` | `tiny` | Preset model architecture (`tiny`, `small`, `medium`, `base`, `large`). |
| `--epochs` | `-e` | `int` | `5` | Number of complete training epochs over the dataset. |
| `--batch-size` | `-b` | `int` | `4` | Micro-batch size per GPU step. |
| `--context-length` | `-l` | `int` | `512` | Max sequence window length (tokens per sample). |
| `--gradient-accumulation-steps` | `-ga` | `int` | `1` | Number of steps to accumulate gradients before updating weights. |
| `--learning-rate` | `-lr` | `float` | `3e-4` | Peak learning rate for AdamW optimizer. |
| `--dataset-dir` | `-d` | `str` | `data` | Directory containing `train.bin` and `validation.bin`. |
| `--checkpoint-dir` | - | `str` | `checkpoints` | Base directory to save versioned model checkpoints `.pt`. |
| `--version` | `-v` | `str` | `None` | Version subdirectory name (e.g. `v1`, `v2`). Auto-incremented if omitted. |
| `--resume` | - | `str` | `None` | Path to existing `.pt` checkpoint file to resume training from. |
| `--compile` | - | `flag` | `False` | Enables PyTorch 2.0 `torch.compile(model)` for speedup on CUDA. |
| `--seed` | - | `int` | `42` | Global RNG seed for weight initialization and shuffle reproducibility. |
| `--max-checkpoints` | - | `int` | `2` | Number of recent periodic checkpoints to retain on disk. |

---

## Step 4: Text Generation & Interactive REPL (`generate.py`)

### Description
Loads trained PyTorch model weights from a `.pt` checkpoint and launches interactive streaming text generation with Top-K, Top-P (nucleus), temperature, and repetition penalty controls.

### Command Syntax & Invocation Examples

#### 1. Interactive Terminal Chat Mode
```bash
PYTHONPATH=. python3 generate.py \
    --checkpoint checkpoints/v1/best_checkpoint_small.pt \
    --tokenizer models/tokenizer
```

#### 2. Single Prompt Execution Mode
```bash
PYTHONPATH=. python3 generate.py \
    --checkpoint checkpoints/v1/best_checkpoint_small.pt \
    --tokenizer models/tokenizer \
    --prompt "Write a TypeScript function to parse JSONL streams:" \
    --max-new-tokens 150 \
    --temperature 0.7 \
    --top-p 0.9
```

### Complete Argument Reference

| Argument | Short | Type | Default | Description |
|:---------|:------|:-----|:--------|:------------|
| `--checkpoint` | `-c` | `str` | `checkpoints/v1/best_checkpoint_small.pt` | Path to PyTorch model checkpoint file (`.pt`). |
| `--tokenizer` | `-t` | `str` | `models/tokenizer` | Path to trained tokenizer directory. |
| `--preset` | `-p` | `str` | Auto-detected | Architecture preset (`tiny`, `small`, `medium`, `large`). Auto-detected if omitted. |
| `--prompt` | - | `str` | `None` | Prompt string. If omitted, launches interactive REPL mode. |
| `--max-new-tokens` | `-n` | `int` | `100` | Maximum number of new tokens to generate. |
| `--temperature` | - | `float` | `0.7` | Temperature scaling (0.0 = greedy, >1.0 = creative/diverse). |
| `--top-k` | - | `int` | `50` | Top-K sampling cutoff (restricts candidate pool to top K tokens). |
| `--top-p` | - | `float` | `0.9` | Top-P (nucleus) sampling cumulative probability threshold. |
| `--context-length` | - | `int` | Auto-detected | Context window size. Auto-detected from preset if omitted. |

---

## Step 5: Post-Training Benchmark Evaluation (`evaluate.py`)

### Description
Evaluates a trained PyTorch model checkpoint on the test set (`data/test.bin` or `output/datasets/txt/test.txt`), computing loss, perplexity, and throughput metrics without altering weights.

### Command Syntax & Invocation Examples
```bash
# Evaluate Best Checkpoint on Test Set
PYTHONPATH=. python3 evaluate.py \
    --checkpoint checkpoints/v1/best_checkpoint_small.pt \
    --tokenizer models/tokenizer \
    --split test \
    --batch-size 8 \
    --output-report output/test_evaluation_report.json
```

### Complete Argument Reference

| Argument | Short | Type | Default | Description |
|:---------|:------|:-----|:--------|:------------|
| `--checkpoint` | `-c` | `str` | Auto-detected | Path to trained PyTorch model checkpoint file (`.pt`). |
| `--tokenizer` | `-t` | `str` | `models/tokenizer` | Path to trained tokenizer directory. |
| `--dataset-dir` | `-d` | `str` | `data` | Directory containing binary dataset files (`data/test.bin`, `data/validation.bin`). |
| `--split` | - | `str` | `test` | Dataset split to evaluate (`test`, `validation`). |
| `--preset` | `-p` | `str` | Auto-detected | Architecture preset (`tiny`, `small`, `medium`, `large`). Auto-detected if omitted. |
| `--batch-size` | `-b` | `int` | `8` | Evaluation batch size. |
| `--output-report` | `-r` | `str` | `output/test_evaluation_report.json` | Path to output JSON evaluation report. |

---

## 🛠️ Summary CLI Sequence

```bash
# 1. Train Tokenizer
PYTHONPATH=. python3 train_tokenizer.py --input output/datasets/txt/train.txt --vocab-size 32000 --output models/tokenizer --stats

# 2. Encode Corpus (encodes train.bin, validation.bin, and test.bin)
PYTHONPATH=. python3 encode_corpus.py --corpus output/datasets/txt --tokenizer models/tokenizer --output data/v1 --stats

# 3. Train GPT Model (saves to checkpoints/v1/)
PYTHONPATH=. python3 train.py --preset small --epochs 5 --batch-size 8 --context-length 512 --dataset-dir data/v1 --checkpoint-dir checkpoints

# 4. Post-Training Test Set Benchmark Evaluation
PYTHONPATH=. python3 evaluate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer --split test

# 5. Inspect Model Architecture, Parameters & Manifest
PYTHONPATH=. python3 inspect_model.py --checkpoint checkpoints/v1/best_checkpoint_small.pt

# 6. Interactive Generation & REPL Chat
PYTHONPATH=. python3 generate.py --checkpoint checkpoints/v1/best_checkpoint_small.pt --tokenizer models/tokenizer
```

