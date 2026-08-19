# 🏛️ Final Master Corpus Assembly Subsystem (`build:corpus`)

The **Corpus Assembly Engine** (`src/corpus/`) is Stage 5 of the pipeline. It reads stratified datasets from `output/split/` and merges each partition (`train`, `validation`, `test`) into final pretraining artifacts (`train.jsonl`/`train.txt`, `validation.jsonl`/`validation.txt`, `test.jsonl`/`test.txt`) and emits the master `corpus_manifest.json`.

---

## 🗺️ Position in Pipeline

```text
output/transformed/ ──→ [validate] ──→ output/validated/
                                              ↓
                                          [dedup]
                                              ↓
                                   output/deduplicated/
                                              ↓
                                      [select:corpus]
                                              ↓
                                     output/selected/
                                              ↓
                                      [split:dataset]
                                              ↓
                                       output/split/
                                              ↓
                                   ⭐ [build:corpus] ⭐
                                              ↓
                                       output/final/
                                       ├── train.jsonl & train.txt
                                       ├── validation.jsonl & validation.txt
                                       ├── test.jsonl & test.txt
                                       └── corpus_manifest.json
```

---

## 📁 Output Artifacts (`output/final/`)

| File Path | Description |
| :--- | :--- |
| `output/final/train.jsonl` | Master training set containing full JSON metadata for all approved sources. |
| `output/final/train.txt` | Clean plain-text pretraining stream with `<|startofdoc|>` and `<|endofdoc|>` delimiters. |
| `output/final/validation.jsonl` | Master validation set with complete JSON metadata across all domains. |
| `output/final/validation.txt` | Clean plain-text validation stream for loss evaluation. |
| `output/final/test.jsonl` | Master held-out test benchmark set for final generalisation evaluation. |
| `output/final/test.txt` | Clean plain-text test stream for benchmark evaluations. |
| `output/final/corpus_manifest.json` | Master audit manifest containing exact token and document counts per partition. |

---

## 📄 Plain-Text TXT Format Specification

The `.txt` pretraining streams extract only document text content, stripped of JSON overhead, and are strictly delimited:

```text
<|startofdoc|>
def calculate_fibonacci(n: int) -> int:
    if n <= 1:
        return n
    return calculate_fibonacci(n - 1) + calculate_fibonacci(n - 2)
<|endofdoc|>

<|startofdoc|>
# Array.prototype.map()
The map() method of Array instances creates a new array populated with the results of calling a provided function on every element in the calling array.
<|endofdoc|>
```

---

## 💻 CLI Commands

```bash
# Assembles output/split/ into output/final/:
npm run build:corpus
```

---

## 📊 Master Release Manifest (`output/final/corpus_manifest.json`)

```json
{
  "corpusVersion": "1.0.0",
  "assembledAt": "2026-08-19T18:05:00.000Z",
  "totalDocuments": 1850000,
  "totalEstimatedTokens": 3850000000,
  "partitions": {
    "train": {
      "documents": 1757500,
      "estimatedTokens": 3657500000,
      "jsonl": "output/final/train.jsonl",
      "txt": "output/final/train.txt"
    },
    "validation": {
      "documents": 55500,
      "estimatedTokens": 115500000,
      "jsonl": "output/final/validation.jsonl",
      "txt": "output/final/validation.txt"
    },
    "test": {
      "documents": 37000,
      "estimatedTokens": 77000000,
      "jsonl": "output/final/test.jsonl",
      "txt": "output/final/test.txt"
    }
  }
}
```
