# 🚀 Large-Scale Pre-Training Data Pipeline (`data_pipeline.yaml`)

The **8-Stage Curation & Sharding Engine** (`cli/data/curate_and_shard.py`) curates, deduplicates, decontaminates, tokenizes, and binary-shards the full multi-billion/trillion-token pre-training corpus from declarative YAML configuration ([`config/yaml/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/data_pipeline.yaml)).

---

## 🗺️ Position in Pipeline Flow

```text
  Local Crawler JSONL Corpora + HuggingFace Remote Streams
                           │
                           ▼
              [curate_and_shard.py] ──> config/yaml/data_pipeline.yaml
                           │
                           ▼
       8-Stage Curation & Deduplication Engine:
       ├── Stage 1: NFKC Normalizer (Preserves diacritics & indentation)
       ├── Stage 2: Quality Filters (Python AST validation & LaTeX checks)
       ├── Stage 3: Exact SHA-256 Deduplication
       ├── Stage 4: MinHash LSH Near-Deduplication (Jaccard ≥ 0.85)
       ├── Stage 5: 13-Gram Benchmark Decontamination (HumanEval, MBPP, GSM8K)
       ├── Stage 6: Parallel Tokenization (65k ProductionPretokenizer, uint32)
       ├── Stage 7: 50M-Token Binary Sharding (uint32 memmap chunks)
       └── Stage 8: Manifest Generation (corpus_manifest.json)
                           │
                           ▼
                  data/shards/
                  ├── shard_00000.bin (50M tokens)
                  ├── shard_00001.bin (50M tokens)
                  └── corpus_manifest.json
                           │
                           ▼
                 [cli/pretraining/train.py]
```

---

## ⚙️ Configuration Reference (`config/yaml/data_pipeline.yaml`)

```yaml
# Corpus Targets
corpus:
  name: "v3"
  target_tokens: 1000000000000        # Target 1 Trillion (1T) tokens for 5B foundation model
  min_tokens_required: 750000000000  # 750B minimum threshold

# Quality Policy
quality_policy:
  never_pad_with_low_quality_data: true
  allow_underfill: true
  report_actual_tokens: true

# Tokenizer Engine
tokenizer:
  path: "models/v3/tokenizer"
  vocab_size: 65536
  dtype: "uint32"                    # Safe 32-bit integer token IDs (no uint16 65536 overflow)
  special_tokens:
    - "<pad>"
    - "<unk>"
    - "<bos>"
    - "<eos>"
    - "<think>"
    - "</think>"
    - "<solution>"
    - "</solution>"
  split_digits: true
  code_indentation_runs: true

# Binary Sharding Parameters
sharding:
  tokens_per_shard: 50000000  # 50M tokens per shard (~200MB per binary chunk, 20,000 shards for 1T)
  output_base_dir: "data/shards"
  num_workers: 8

# Deduplication Engine
deduplication:
  exact_hash: true
  minhash_lsh: true
  minhash_threshold: 0.85
  shingle_size: 5
  num_perm: 64

# Benchmark Decontamination
decontamination:
  check_contamination: true
  n_gram_size: 13
  benchmark_sets:
    - "openai/openai_humaneval"
    - "google-research-datasets/mbpp"
    - "openai/gsm8k"

# Multi-Domain Composite Sources & Quality Filters
sources:
  # 1. Polyglot Code, Repositories, Documentation & Tests (250B tokens / 25%)
  code:
    type: "hf_stream"
    dataset_name: "bigcode/the-stack-v2"
    languages:
      - "python"
      - "typescript"
      - "javascript"
      - "rust"
      - "cpp"
      - "go"
      - "java"
      - "sql"
      - "bash"
    domain: "code"
    mixture_weight: 0.25
    filters:
      ast_syntax_check: true
      min_lines: 5
      strip_minified: true

  # 2. Mathematical Reasoning, Proofs & Problem Sets (150B tokens / 15%)
  math:
    domain: "math"
    mixture_weight: 0.15
    sub_sources:
      - name: "open-web-math"
        dataset: "open-web-math/open-web-math"
        weight: 0.70  # 70% Web Math Discussions & Equations
      - name: "proof-pile-2"
        dataset: "EleutherAI/proof-pile-2"
        weight: 0.30  # 30% Formal Proofs, Lean, Isabelle, ArXiv Textbooks
    filters:
      preserve_latex: true
      min_math_density: 0.05

  # 3. High-Quality Educational Textbooks & Science (250B tokens / 25%)
  educational:
    type: "hf_stream"
    dataset_name: "HuggingFaceFW/fineweb-edu"
    domain: "text"
    mixture_weight: 0.25
    filters:
      min_edu_score: 3.5

  # 4. True General Knowledge: Encyclopedias, Books & Web (250B tokens / 25%)
  general:
    domain: "text"
    mixture_weight: 0.25
    sub_sources:
      - name: "wikipedia"
        dataset: "wikimedia/wikipedia"
        subset: "20231101.en"
        weight: 0.30  # ~7.5% of total corpus (Dense Factual Knowledge)
      - name: "books-pg19"
        dataset: "emozilla/pg19"
        weight: 0.30  # ~7.5% of total corpus (Long-form Narrative Coherence)
      - name: "fineweb-2-general"
        dataset: "HuggingFaceFW/fineweb-2"
        weight: 0.40  # ~10% of total corpus (Broad Modern Reference)
    filters:
      min_length: 100
      max_repetition_ratio: 0.20

  # 5. African Languages & Curated Multilingual Corpora (100B tokens target / 10%)
  african_data:
    domain: "text"
    mixture_weight: 0.10
    sub_sources:
      - name: "local-crawler-corpus"
        type: "local"
        input_path: "data/corpus/african_data.jsonl"
        weight: 0.50
      - name: "afriberta-corpus"
        dataset: "masakhane/afriberta-corpus"
        weight: 0.50
    languages:
      - "yoruba"
      - "hausa"
      - "igbo"
      - "swahili"
      - "amharic"
      - "zulu"
      - "xhosa"
    filters:
      min_length: 50
      max_repetition_ratio: 0.20
```

---

## 💻 CLI Commands

```bash
# Process all sources and emit binary shards:
PYTHONPATH=. .venv/bin/python3 cli/data/curate_and_shard.py \
  --config config/yaml/data_pipeline.yaml

# Process a single domain only (e.g. African data):
PYTHONPATH=. .venv/bin/python3 cli/data/curate_and_shard.py \
  --config config/yaml/data_pipeline.yaml \
  --source african_data

# Inspect binary shard tokens and metadata:
PYTHONPATH=. .venv/bin/python3 cli/data/inspect_shards.py \
  --manifest data/shards/corpus_manifest.json \
  --tokenizer models/v3/tokenizer
```
