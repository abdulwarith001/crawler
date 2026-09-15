# ✂️ Stratified Dataset Splitter Subsystem (`split:dataset`)

The **Stratified Dataset Splitter** (`src/splitter/`) is Stage 4 of the data preparation pipeline. It reads budgeted, selected datasets from `output/selected/` and performs **independent stratified splitting** on every source dataset into canonical `train`, `validation`, and `test` partitions, preventing domain starvation in evaluation benchmarks.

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
                                   ⭐ [split:dataset] ⭐
                                              ↓
                                       output/split/
                                       ├── train/{source}.jsonl
                                       ├── validation/{source}.jsonl
                                       └── test/{source}.jsonl
                                              ↓
                                      [build:corpus]
                                              ↓
                                       output/final/
```

---

## 🏗️ Stratified Splitting Architecture

### ⚖️ Why Stratified Per-Source Splitting?
In a naive global random split, high-volume sources (e.g. GitHub or Common Crawl) could dominate 90%+ of the validation set, starving smaller but critical domains like **Competitive Programming**, **Textbooks**, or **Math**.

**With Stratified Splitting:**
* Each source independently contributes its exact configured ratio (e.g. **95% Train, 3% Validation, 2% Test**).
* Your evaluation loss curve accurately reflects code generation, math reasoning, algorithmic problem solving, and API knowledge in equal proportion.

---

## 📁 Output Directory Structure (`output/split/`)

```text
output/split/
├── train/
│   ├── github.jsonl
│   ├── stackoverflow.jsonl
│   ├── books.jsonl
│   ├── reddit.jsonl
│   ├── devdocs.jsonl
│   ├── wikipedia_dump.jsonl
│   ├── cp.jsonl
│   ├── commoncrawl.jsonl
│   └── documentation.jsonl
├── validation/
│   ├── github.jsonl
│   ├── stackoverflow.jsonl
│   └── ...
├── test/
│   ├── github.jsonl
│   ├── stackoverflow.jsonl
│   └── ...
├── split_manifest.json
└── split_report.json
```

---

## ⚙️ Configuration (`config/json/splitter.json`)

```json
{
  "inputDir": "output/selected",
  "outputDir": "output/split",
  "trainRatio": 0.95,
  "validationRatio": 0.03,
  "testRatio": 0.02,
  "seed": 42,
  "shuffle": true,
  "manifestOutputPath": "output/split/split_manifest.json"
}
```

---

## 💻 CLI Commands

```bash
# Run stratified split across all selected sources:
npm run split:dataset

# Custom ratios via CLI flags:
npm run split:dataset -- --train-ratio 0.95 --validation-ratio 0.03 --test-ratio 0.02 --seed 42
```

---

## 📊 Manifest Accounting (`output/split/split_manifest.json`)

The split manifest records exact token and document distributions for every source:

```json
{
  "corpusVersion": "1.0.0",
  "corpusHash": "sha256-split-1771340000000",
  "splitRatios": {
    "train": 0.95,
    "validation": 0.03,
    "test": 0.02
  },
  "randomSeed": 42,
  "totalDocumentCount": 1850000,
  "trainCount": 1757500,
  "validationCount": 55500,
  "testCount": 37000,
  "sources": {
    "github": {
      "source": "github",
      "candidateDocuments": 580210,
      "candidateTokens": 1602450000,
      "trainDocuments": 551199,
      "trainTokens": 1522327500,
      "validationDocuments": 17406,
      "validationTokens": 48073500,
      "testDocuments": 11605,
      "testTokens": 32049000
    },
    "stackoverflow": {
      "source": "stackoverflow",
      "candidateDocuments": 256000,
      "candidateTokens": 401200000,
      "trainDocuments": 243200,
      "trainTokens": 381140000,
      "validationDocuments": 7680,
      "validationTokens": 12036000,
      "testDocuments": 5120,
      "testTokens": 8024000
    }
  }
}
```
