# Production 8-Stage Data Curation & Sharding Engine (`llm/data_pipeline`)

The **Data Pipeline Subsystem** provides a production-grade, 8-stage data curation, deduplication, decontamination, and binary sharding framework. It bridges our **TypeScript Web Crawler (`src/`)** and **Open Foundation Corpora (FineWeb-Edu, The Stack v2, OpenWebMath, Proof-Pile-2, Books, African Data)** into high-throughput memory-mapped binary shards for pre-training.

---

## 1. The 8-Stage Pipeline Architecture

```mermaid
flowchart TD
    subgraph S["1. Multi-Source Ingestion Channels"]
        S1["Open Datasets (HF Streaming)<br/>• FineWeb-Edu & FineWeb2<br/>• The Stack v2 (Polyglot Code)<br/>• OpenWebMath & Proof-Pile-2<br/>• Books, Tech Docs, Wikipedia"]
        S2["TypeScript Crawler (src/)<br/>• Curated African Corpora<br/>• Specialized Documentation"]
    end

    subgraph P["2. The 8-Stage Processing Engine (llm/data_pipeline/)"]
        N["Stage 1: Document Normalization<br/>(Unicode NFKC, Whitespace, Quotes)"]
        QF["Stage 2: Domain Quality Filtering<br/>(Code AST checks, LaTeX math preservation, Edu scoring)"]
        ED["Stage 3: Exact Deduplication<br/>(SHA-256 document hashing)"]
        ND["Stage 4: Near Deduplication<br/>(MinHash LSH 5-gram Jaccard similarity >= 0.85)"]
        CC["Stage 5: Benchmark Contamination Filtering<br/>(13-gram filter against HumanEval, MBPP, GSM8K)"]
        TK["Stage 6: Tokenization Engine<br/>(BPE with digit-splitting, code indentations, African diacritics)"]
        SH["Stage 7: Dynamic Binary Sharding<br/>(50M tokens/chunk = ~100MB per .bin file)"]
        MA["Stage 8: Corpus Manifest & Token Accounting<br/>(Generates corpus_manifest.json with exact token distributions)"]
    end

    subgraph Output["3. Storage & Training"]
        DS["Dynamic Binary Shards (data/shards/*)<br/>• data/shards/code/<br/>• data/shards/math/<br/>• data/shards/edu/<br/>• data/shards/african_data/<br/>• data/shards/general/"]
        MIX["WeightedDataMixer & ShardedGPTDataset<br/>(Dynamic Mixing & Upsampling)"]
        TR["FSDP Pre-Training Engine"]
    end

    S1 & S2 --> N
    N --> QF --> ED --> ND --> CC --> TK --> SH --> MA
    MA --> DS --> MIX --> TR
```

---

## 2. Declarative Configuration (`config/yaml/data_pipeline.yaml`)

Configure sources, quality rules, and target mixture weights in [`config/yaml/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/data_pipeline.yaml):

```yaml
tokenizer:
  path: "models/v2/tokenizer"
  vocab_size: 65536
  dtype: "uint16"
  split_digits: true
  code_indentation_runs: true

sharding:
  tokens_per_shard: 50000000  # 50M tokens (~100MB per binary chunk)
  output_base_dir: "data/shards"
  num_workers: 8

deduplication:
  exact_hash: true
  minhash_lsh: true
  minhash_threshold: 0.85

decontamination:
  check_contamination: true
  n_gram_size: 13
  benchmark_sets:
    - "openai/openai_humaneval"
    - "google-research-datasets/mbpp"
    - "openai/gsm8k"

sources:
  code:
    type: "hf_stream"
    dataset_name: "bigcode/the-stack-v2"
    domain: "code"
    mixture_weight: 0.35

  math:
    type: "hf_stream"
    dataset_name: "open-web-math/open-web-math"
    domain: "math"
    mixture_weight: 0.25

  educational:
    type: "hf_stream"
    dataset_name: "HuggingFaceFW/fineweb-edu"
    domain: "text"
    mixture_weight: 0.25

  african_data:
    type: "local"
    input_path: "data/corpus/african_data.jsonl"
    domain: "text"
    mixture_weight: 0.05
    upsample_factor: 2.0
```

---

## 3. CLI Commands

### A. Execute Pipeline & Sharding
```bash
# Process all sources
PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml

# Or process a single source (e.g. local African crawler output)
PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/data_pipeline.yaml --source african_data
```

### B. Inspect Shards & View Corpus Manifest
```bash
# View corpus manifest summary report
PYTHONPATH=. python3 cli/data/inspect_shards.py --manifest data/shards/corpus_manifest.json

# Decode and inspect sample tokens from a shard
PYTHONPATH=. python3 cli/data/inspect_shards.py --shard-file data/shards/african_data/shard_00000.bin --num-tokens 50
```
