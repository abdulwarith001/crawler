# 🎯 Production Tokenizer Corpus Preparation Engine (`prepare_tokenizer.yaml`)

The **Tokenizer Corpus Preparation Engine** (`cli/data/prepare_tokenizer_sample.py`) samples a balanced, representative multi-domain dataset with strict, independent byte quotas from declarative YAML configuration ([`config/yaml/prepare_tokenizer.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/prepare_tokenizer.yaml)).

---

## 🗺️ Position in Pipeline Flow

```text
  Local Crawler JSONL Corpora + HuggingFace Remote Streams
                           │
                           ▼
             [prepare_tokenizer_sample.py] ──> config/yaml/prepare_tokenizer.yaml
                           │
                           ▼
                 output/tokenizer/
                 ├── train.txt (500 MB balanced corpus)
                 └── corpus_manifest.json (Accounting report)
                           │
                           ▼
                 [train_tokenizer.py] ──> config/yaml/tokenizer.yaml
                           │
                           ▼
                 models/v3/tokenizer/ (65,536 vocabulary)
```

---

## ⚙️ Configuration Reference (`config/yaml/prepare_tokenizer.yaml`)

```yaml
output_path: "output/tokenizer/train.txt"
target_mb: 500
seed: 42

# Domain Allocation Quotas (Strict independent byte budgets)
quotas:
  code: 0.35        # 35% Polyglot Code (175 MB)
  math: 0.25        # 25% Mathematical LaTeX & Proofs (125 MB)
  educational: 0.25 # 25% Explanatory Textbooks (125 MB)
  african: 0.15     # 15% Curated African Languages (75 MB)

# Code Language Breakdown
code_languages:
  python: 0.30
  typescript: 0.20
  javascript: 0.15
  rust: 0.10
  cpp: 0.10
  go: 0.05
  java: 0.05
  sql: 0.03
  bash: 0.02

# African Sources with Automatic Remote Fallback
african_sources:
  local_paths:
    - "data/corpus/african_data.jsonl"
    - "data/corpus/yoruba.jsonl"
    - "data/corpus/hausa.jsonl"
    - "data/corpus/igbo.jsonl"
    - "output/corpus/corpus.jsonl"
  hf_dataset: "masakhane/afriberta-corpus"

# Remote Streaming Datasets
remote_datasets:
  code: "bigcode/the-stack-v2"
  math: "open-web-math/open-web-math"
  educational: "HuggingFaceFW/fineweb-edu"
  educational_subset: "sample-10BT"

# Safe Normalization (Preserves African Diacritics & Code Formatting)
normalization:
  form: "NFKC"
  exact_dedup: true

# Quality Filters
quality:
  min_document_chars: 100
  max_repetition_ratio: 0.20

# Shuffling & Accounting
shuffle:
  enabled: true
  seed: 42

statistics:
  enabled: true
  output_path: "output/tokenizer/corpus_manifest.json"
```

---

## 💻 CLI Commands

```bash
# Execute standard 500 MB sampling from YAML config:
PYTHONPATH=. .venv/bin/python3 cli/data/prepare_tokenizer_sample.py \
  --config config/yaml/prepare_tokenizer.yaml

# Or via npm shortcut:
npm run prepare:tokenizer:sample

# Override target size on the fly (e.g. 50 MB for fast test):
PYTHONPATH=. .venv/bin/python3 cli/data/prepare_tokenizer_sample.py \
  --config config/yaml/prepare_tokenizer.yaml \
  --target-mb 50
```
