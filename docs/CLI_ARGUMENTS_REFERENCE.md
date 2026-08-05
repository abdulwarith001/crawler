# Simple Settings & Arguments Reference

A simple plain-English guide explaining what every setting means, its default value, and all available options.

---

## 🔤 1. Tokenizer Training Settings (`train_tokenizer.py`)

Controls how your custom vocabulary dictionary is built from your corpus text.

| Argument | Meaning | Default | Available / Allowed Values | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| `--vocab-size`, `-v` | **Dictionary Size**: Total number of subwords to learn. | `32000` | `16000` (Small) <br> `32000` (Standard / LLaMA style) <br> `50257` (GPT-2 / GPT-3 style) <br> `64000` (Large Code) | **Higher values** compress text into fewer tokens, but increase embedding size. |
| `--min-frequency`, `-f` | **Min Frequency**: Minimum times a character pair must appear to become a token. | `2` | `1` (Keep everything) <br> `2` (Standard) <br> `5` or `10` (Filter rare typos) | Prevents rare typos or weird symbols from becoming unique vocabulary tokens. |
| `--corpus` | **Corpus File**: Path to the plain text file. | `output/dev-to.corpus.txt` | Any `.txt` file path | The text file used to learn vocabulary. |
| `--output`, `-o` | **Save Folder**: Output folder for tokenizer files. | `models/tokenizer` | Any folder path | Where `vocab.json` and `merges.txt` are saved. |

---

## 🧠 2. Model Training Settings (`train.py`)

Controls how your AI model trains on data.

| Argument | Meaning | Default | Available / Allowed Values | How to Choose |
| :--- | :--- | :--- | :--- | :--- |
| `--preset`, `-p` | **Model Size**: Architecture size and capacity. | `tiny` | `tiny` (~15M params) <br> `small` (~125M params) <br> `medium` (or `base`, ~350M params) <br> `large` (~774M params) | `tiny` for local Mac testing. <br> `small` for Cloud GPUs (RTX 4090 / A40). |
| `--epochs`, `-e` | **Dataset Passes**: Total passes through full dataset. | `5` | `1` (Quick test) <br> `2` - `5` (Standard training) <br> `10+` (Deep training) | Set to `1` for quick runs. |
| `--batch-size`, `-b` | **Batch Size**: Number of sequences read at once per step. | `4` | `1`, `2`, `4`, `8` (Local Mac) <br> `16`, `32`, `64` (Cloud GPUs) | Keep low (`4`) on Mac to prevent out-of-memory crashes. |
| `--context-length`, `-l` | **Memory Window**: Sequence length per sample in tokens. | `512` | `128` (Short fragments) <br> `256`, `512` (Standard) <br> `1024` (Long code & docs) | Higher values allow the AI to remember longer context. |
| `--gradient-accumulation-steps`, `-ga` | **Batch Multiplier**: Accumulates small batches to mimic a large batch. | `1` | `1`, `2`, `4`, `8`, `16`, `32` | Set to `16` on Mac when using `batch-size 4`. |
| `--learning-rate`, `-lr` | **Learning Rate**: Peak step size for weight updates. | `3e-4` | `1e-4` (Conservative) <br> `3e-4` (Standard) <br> `6e-4` (Fast / High Batch) | Higher for large batch sizes. |
| `--dataset-dir`, `-d` | **Data Folder**: Location of binary dataset. | `data` | Any valid folder path | Folder containing `train.bin` and `validation.bin`. |
| `--checkpoint-dir` | **Checkpoint Folder**: Where `.pt` model files save. | `checkpoints` | Any valid folder path | Output directory for saved checkpoints. |
| `--seed` | **Random Seed**: Seed for reproducibility. | `42` | Any integer (e.g. `42`, `123`) | Ensures identical training runs. |

---

## 💬 3. Text Generation & Sampling Settings (`generate.py`)

Controls how your trained AI generates text or code completions.

| Argument | Meaning | Default | Available / Allowed Values | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| `--checkpoint`, `-c` | **Model File**: Saved PyTorch model checkpoint. | `checkpoints/best_checkpoint_tiny.pt` | Any valid `.pt` file path | Points to your trained model file. |
| `--prompt` | **Prompt**: Starting text for completion. | `None` | Any text string (e.g. `"def hello():"`) | Leave blank to open interactive chat mode. |
| `--max-new-tokens`, `-n` | **Max Tokens**: Tokens generated per prompt. | `100` | Any integer `> 0` (e.g. `30`, `100`, `250`) | Controls output response length. |
| `--temperature` | **Creativity Slider**: Controls randomness. | `0.7` | `0.0` (Greedy / Exact) <br> `0.2 - 0.4` (Focused Code) <br> `0.7 - 0.8` (Creative Text) <br> `1.0+` (High Randomness) | Lower (`0.3`) for code; higher (`0.7`) for writing. |
| `--top-k` | **Top-K Filter**: Restricts choices to top K words. | `50` | `0` (Disabled) <br> `10`, `40`, `50`, `100` | Filters out low probability nonsense words. |
| `--top-p` | **Nucleus Filter**: Restricts choices by cumulative prob. | `0.9` | `0.0` to `1.0` (e.g. `0.9`, `0.95`) | Keeps candidate pool focused. |

---

## 📦 4. Corpus Encoding Settings (`encode_corpus.py`)

Converts text into binary files (`data/train.bin`).

| Argument | Meaning | Default | Available / Allowed Values |
| :--- | :--- | :--- | :--- |
| `--train-split`, `-s` | **Train/Validation Split**: Ratio of data used for training. | `0.95` | `0.80` (80% train / 20% val) <br> `0.90` (90% train / 10% val) <br> `0.95` (95% train / 5% val) |
| `--seed` | **Split Seed**: Shuffling seed. | `42` | Any integer |

---

## 🕷️ 5. Web Crawler Settings (`npm run pipeline`)

| Argument | Meaning | Default | Available / Allowed Values |
| :--- | :--- | :--- | :--- |
| `--seed`, `-s` | **Start URL**: Initial website URL to scrape. | `"https://dev.to/"` | Any website URL (e.g. `https://react.dev/blog`) |
| `--depth`, `-d` | **Link Depth**: Link depth traversal limit. | `4` | `1`, `2`, `3`, `4`, `5` |
| `--maxPages`, `-m` | **Page Limit**: Maximum total pages to crawl. | `150` | `10`, `50`, `150`, `500`, `1000` |

---

## 📐 6. Model Presets Summary

Summary of presets defined in [llm/config/defaults.py](file:///Users/engmare/personal-projects/crawler/llm/config/defaults.py):

| Preset | Layers | Embed Dim | Heads | MLP Dim | Total Params | Best Used For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tiny`** | 6 | 384 | 6 | 1536 | ~15 Million | Quick local testing on your Mac |
| **`small`** | 12 | 768 | 12 | 3072 | ~124 Million | Standard GPT-2 Small for Cloud GPUs |
| **`medium`** (or `base`) | 24 | 1024 | 16 | 4096 | ~350 Million | Standard GPT-2 Medium for higher accuracy |
| **`large`** | 36 | 1280 | 20 | 5120 | ~774 Million | Standard GPT-2 Large for production models |
