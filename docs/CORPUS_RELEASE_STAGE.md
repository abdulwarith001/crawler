# 📦 Official Corpus Release Stage (`CorpusBuilder`)

The **Corpus Builder** (`src/corpus/`) is the official release stage of the AI Training Pipeline. It consumes clean deduplicated training documents (`output/deduplicated/deduplicated.jsonl`) and creates an **immutable corpus release bundle** in `output/corpus/` consumed by all downstream training stages (Dataset Splitter, Tokenizer, Trainer).

```
Collectors ➔ Extractors ➔ Transformers ➔ Validators ➔ Deduplication Engine ➔ [ CORPUS BUILDER ] ➔ Dataset Splitter ➔ Tokenizer ➔ Training
```

---

## 🏗️ Release Bundle Artifacts (`output/corpus/`)

| Artifact File | Description |
| :--- | :--- |
| **`corpus.jsonl`** | The complete, immutable release dataset containing all deduplicated training documents. |
| **`manifest.json`** | Release metadata: version (`1.0.0`), UTC timestamp, total document count, SHA-256 hash checksum, and release status (`IMMUTABLE_RELEASE`). |
| **`statistics.json`** | Aggregate volume metrics: total documents, total character count, total word count, average document length. |
| **`source_breakdown.json`** | Distribution breakdown by data source (`github`, `documentation`, `stackoverflow`, `wikipedia`) with document counts and percentages. |
| **`license_report.json`** | Distribution count of document software/content licenses present in metadata (`MIT`, `Apache-2.0`, `CC-BY-SA-4.0`, etc.). |
| **`corpus_hash.txt`** | Text file containing the exact SHA-256 checksum hash of `corpus.jsonl` for checksum verification. |

---

## 💻 Command Usage

```bash
# Build official corpus release from output/deduplicated/deduplicated.jsonl:
npm run build:corpus

# Custom input/output paths:
npm run build:corpus -- output/deduplicated/deduplicated.jsonl output/corpus/corpus.jsonl
```
