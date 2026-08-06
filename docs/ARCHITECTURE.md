# 🏗️ AI Training Data Pipeline Architecture (V2)

```text
Collectors
    │
    ▼
Extractors
    │
    ▼
Transformers
    │
    ▼
Validators (output/validated/*.jsonl)
    │
    ▼
Deduplication Engine (Input: output/validated/*.jsonl ➔ Output: output/deduplicated/deduplicated.jsonl)
    │
    ▼
Corpus Builder (Input: output/deduplicated/deduplicated.jsonl ➔ Output: Official Immutable Release Bundle)
    ├── output/corpus/corpus.jsonl
    ├── output/corpus/manifest.json
    ├── output/corpus/statistics.json
    ├── output/corpus/source_breakdown.json
    ├── output/corpus/license_report.json
    └── output/corpus/corpus_hash.txt
    │
    ▼
Dataset Splitter (Input: output/corpus/corpus.jsonl ➔ Output: output/datasets/)
    ├── output/datasets/train.jsonl
    ├── output/datasets/validation.jsonl
    ├── output/datasets/test.jsonl
    ├── output/datasets/train.txt
    ├── output/datasets/validation.txt
    ├── output/datasets/test.txt
    ├── output/datasets/split_manifest.json
    └── output/datasets/split_report.json

(Final Stage of JS Data Pipeline)
```

---

## ⚡ Stage Responsibility Matrix

| Stage | Responsibility | Input | Output |
| :--- | :--- | :--- | :--- |
| **Collectors** | Download raw data from source APIs and crawl target domains without transformation. | Target repos / URLs | `output/raw/<plugin>/` |
| **Extractors** | Extract usable text and code content from raw raw files. | `output/raw/<plugin>/` | `output/extracted/<plugin>/` |
| **Transformers** | Normalize extracted content into canonical project schemas (`TransformedDocument`). | `output/extracted/<plugin>/` | `output/transformed/<plugin>.jsonl` |
| **Validators** | Validate schema compliance, required fields, normalize metadata, and log rejection audit trails. | `output/transformed/<plugin>.jsonl` | `output/validated/<plugin>.jsonl` & `validation-report.json` |
| **Deduplication Engine** | Multi-stage duplicate detection (Exact, Normalized, SimHash, MinHash LSH, CodeSimilarity) and quality retention. | `output/validated/` | `output/deduplicated/deduplicated.jsonl` & `duplicates_removed.json` |
| **Corpus Builder** | Official release stage creating an immutable release bundle with release manifest, statistics, source breakdown, license report, and SHA-256 hash checksums. | `output/deduplicated/deduplicated.jsonl` | `output/corpus/` (`corpus.jsonl`, `manifest.json`, `statistics.json`, `source_breakdown.json`, `license_report.json`, `corpus_hash.txt`) |
| **Dataset Splitter** | Final stage of JS data pipeline. Creates deterministic, reproducible JSONL and plain-text TXT datasets (`train`, `validation`, `test`) with `<|endofdoc|>` separators, manifest, and report. | `output/corpus/corpus.jsonl` | `output/datasets/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`, `train.txt`, `validation.txt`, `test.txt`, `split_manifest.json`, `split_report.json`) |
