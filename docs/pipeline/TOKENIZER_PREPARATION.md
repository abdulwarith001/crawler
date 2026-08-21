# 🎯 Tokenizer Corpus Preparation Engine (`prepare:tokenizer`)

The **Tokenizer Corpus Preparation Engine** (`src/tokenizer/`) samples a high-quality, token-budgeted, and source-proportional training corpus (~75M–100M tokens) directly from selected sources (`output/selected/`).

---

## 🗺️ Position in Pipeline

```text
                    output/selected/
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
      [split:dataset]          ⭐ [prepare:tokenizer] ⭐
             ↓                         ↓
       output/split/            output/tokenizer/
             ↓                  ├── train.txt (~100M tokens)
      [build:corpus]            ├── train.jsonl
             ↓                  └── tokenizer_manifest.json
       output/final/                   ↓
       (3.17B tokens)         [train_tokenizer.py]
             │                         ↓
             │                 models/v2/tokenizer/
             │                 (32,768 vocab)
             │                         │
             └──────────┬──────────────┘
                        ▼
               [encode_corpus.py]
                        ↓
                     data/v2/ (train.bin, validation.bin, test.bin)
```

---

## ⚙️ Configuration (`config/tokenizer_preparation.json`)

```json
{
  "inputDir": "output/selected",
  "selectionReportPath": "output/selected/selection_report.json",
  "outputDir": "output/tokenizer",
  "targetTokens": 100000000,
  "seed": 42,
  "shuffle": true,
  "sourceOverrides": {}
}
```

### Key Configuration Parameters:
* **`inputDir`**: Source directory containing balanced `.jsonl` files (`output/selected`).
* **`selectionReportPath`**: Reads `selection_report.json` to automatically inherit exact source/language token ratios.
* **`targetTokens`**: Target sample size (default: `100,000,000` tokens).
* **`seed`**: Deterministic RNG seed for 100% reproducible sampling.
* **`sourceOverrides`**: Optional per-source token overrides if specific domain boosting is desired.

---

## 💻 CLI Commands

```bash
# Standard Tokenizer Corpus Sampling (~100M tokens):
npm run prepare:tokenizer

# Custom token target via CLI flags:
npm run prepare:tokenizer -- --target-tokens 75000000 --seed 42
```

---

## 📁 Output Artifacts (`output/tokenizer/`)

1. **`train.txt`**: High-performance plain text stream with `<|endofdoc|>` delimiters, consumed directly by `train_tokenizer.py`.
2. **`train.jsonl`**: Provenance JSONL containing document `id`, `source`, `language`, `title`, and `estimatedTokens` for auditing.
3. **`tokenizer_manifest.json`**: Complete audit report recording target vs. actual token counts, document totals per source, and input SHA-256 hashes.
