# Comprehensive CLI Settings & Arguments Reference

A clear reference guide detailing all command-line arguments, default values, allowed options, and usage guidance across the Data Pipeline and AI Model Engine.

---

## 🕷️ 1. Master Data Pipeline (`npm run pipeline`)

Runs all 7 pipeline stages sequentially.

| Argument / Flag | Description | Default | Example Usage |
| :--- | :--- | :--- | :--- |
| `--skip-collect` | Skip Stage 1 collectors (if raw data downloaded). | `false` | `npm run pipeline -- --skip-collect` |
| `--skip-extract` | Skip Stage 2 extractors. | `false` | `npm run pipeline -- --skip-extract` |
| `--skip-transform` | Skip Stage 3 transformers. | `false` | `npm run pipeline -- --skip-transform` |
| `--skip-validate` | Skip Stage 4 validation engine. | `false` | `npm run pipeline -- --skip-validate` |
| `--skip-dedup` | Skip Stage 5 deduplication engine. | `false` | `npm run pipeline -- --skip-dedup` |
| `--skip-corpus` | Skip Stage 6 official corpus builder. | `false` | `npm run pipeline -- --skip-corpus` |
| `--skip-split` | Skip Stage 7 dataset splitter. | `false` | `npm run pipeline -- --skip-split` |

---

## 🔤 2. Tokenizer Training (`train_tokenizer.py`)

Builds subword BPE vocabulary from text corpus.

| Argument | Meaning | Default | Allowed / Recommended Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--input`, `-i` | Input text corpus file | `output/datasets/txt/train.txt` | Any `.txt` or `.jsonl` path | Text file used to learn BPE merges. |
| `--vocab-size`, `-v` | Target vocabulary size | `32000` | `16000`, `32000`, `50257`, `65536` | Higher values compress text into fewer tokens. |
| `--output`, `-o` | Model output directory | `models/tokenizer` | Any directory path (e.g. `models/v2_multisource/tokenizer`) | Directory saving `vocab.json`, `merges.txt`. |
| `--verbose` | Print BPE training logs | `false` | Flag | Displays merge progress during training. |
| `--stats` | Print training statistics | `false` | Flag | Displays compression ratio summary. |

---

## 📦 3. Corpus Binary Encoder (`encode_corpus.py`)

Converts text corpus into zero-memory C-aligned binary files (`train.bin`, `validation.bin`).

| Argument | Meaning | Default | Allowed Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--corpus`, `-c` | Input raw text corpus | `output/datasets/txt/train.txt` | Any `.txt` or `.jsonl` file | Input text corpus file to encode. |
| `--tokenizer`, `-t` | Tokenizer directory | `models/tokenizer` | Any valid tokenizer directory | Path containing `vocab.json` & `merges.txt`. |
| `--output`, `-o` | Output binary directory | `data` | Any valid directory (e.g. `data/v2_multisource`) | Where `train.bin` & `validation.bin` are saved. |
| `--train-split` | Train/Val ratio split | `0.95` | `0.80`, `0.90`, `0.95` | Fraction of tokens assigned to `train.bin`. |
| `--seed` | Random seed | `42` | Any integer | Guarantees deterministic splitting. |

---

## 🧠 4. Model Training (`train.py`)

Trains PyTorch GPT checkpoints.

| Argument | Meaning | Default | Allowed Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--preset`, `-p` | Architecture size | `tiny` | `tiny`, `small`, `medium` (or `base`), `large` | `tiny` (~15M), `small` (~125M), `medium` (~350M). |
| `--epochs`, `-e` | Total training epochs | `5` | `1` to `20` | Number of passes over dataset. |
| `--batch-size`, `-b` | Batch size per GPU step | `4` | `4`, `8`, `16`, `32` | Lower on local GPU/MPS to prevent OOM. |
| `--context-length`, `-l` | Context window size | `512` | `128`, `512`, `1024` | Token context length per sample. |
| `--gradient-accumulation-steps` | Gradient accumulation | `1` | `1`, `4`, `8`, `16` | Accumulates micro-batches to emulate large batch size. |
| `--learning-rate`, `-lr` | Learning rate peak | `3e-4` | `1e-4` to `6e-4` | Peak AdamW learning rate. |
| `--dataset-dir`, `-d` | Binary data directory | `data` | Any valid folder path | Folder containing `train.bin`. |
| `--checkpoint-dir` | Checkpoints folder | `checkpoints` | Any valid folder path | Output directory for `.pt` model files. |

---

## 💬 5. Text Generation & Sampling (`generate.py`)

Prompts trained model with streaming BPE decoding.

| Argument | Meaning | Default | Allowed Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--checkpoint`, `-c` | Saved model checkpoint | `checkpoints/best_checkpoint_medium.pt` | Any valid `.pt` file | PyTorch model checkpoint path. |
| `--tokenizer`, `-t` | Tokenizer directory | `models/tokenizer` | Any valid tokenizer directory | Path to tokenizer folder. |
| `--preset`, `-p` | Architecture preset | Auto-detected | `tiny`, `small`, `medium`, `large` | Auto-detects preset from checkpoint name. |
| `--prompt` | Input prompt text | `None` | Any text string | If omitted, launches interactive REPL chat. |
| `--max-new-tokens`, `-n` | Max tokens generated | `100` | Any positive integer | Maximum tokens generated per prompt. |
| `--temperature` | Sampling temperature | `0.7` | `0.0` (Greedy) to `1.0` (Creative) | Controls randomness. Lower (`0.3`) for code. |
| `--top-k` | Top-K sampling filter | `50` | `0` (Disabled), `10`, `50` | Filters low-probability tokens. |
| `--top-p` | Nucleus sampling filter | `0.9` | `0.0` to `1.0` | Keeps top cumulative probability tokens. |

---

## 📐 6. Model Architecture Presets Summary

Defined in [llm/config/defaults.py](file:///Users/engmare/personal-projects/crawler/llm/config/defaults.py):

| Preset Name | Layers | Embed Dim | Heads | MLP Dim | Total Parameters | Context Window |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tiny`** | 6 | 384 | 6 | 1536 | ~15 Million | 512 |
| **`small`** | 12 | 768 | 12 | 3072 | ~124 Million | 512 |
| **`medium`** (or `base`) | 24 | 1024 | 16 | 4096 | ~350 Million | 1024 |
| **`large`** | 36 | 1280 | 20 | 5120 | ~774 Million | 1024 |
