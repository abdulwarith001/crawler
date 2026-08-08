# ✂️ Dataset Splitter Subsystem

The **Dataset Splitter** (`src/splitter/`) is the **FINAL stage** of the JavaScript data preparation pipeline. It reads the clean release corpus (`output/corpus/corpus.jsonl`) and creates canonical JSONL and plain-text TXT datasets (`train`, `validation`, `test`) along with release manifests and execution reports.

```text
Collectors ➔ Extractors ➔ Transformers ➔ Validators ➔ Deduplication Engine ➔ Corpus Builder ➔ [ DATASET SPLITTER ]
```

---

## 🏗️ Architecture & Data Flow

```text
src/splitter/
├── types/                              # Zod Schemas & Split Manifest/Report Types
│   └── index.ts
├── config/                             # Splitter Configuration & Ratio Validator
│   ├── splitterConfig.ts
│   └── splitterConfigLoader.ts
├── prng/                               # Cross-Platform Deterministic PRNG & Shuffle
│   └── mulberry32.ts                   # 32-bit Mulberry32 PRNG & Fisher-Yates Shuffle
├── storage/                            # Pass-1 Counter & Pass-2 Streaming Writers
│   └── splitterStream.ts               # Open file handle manager & <|endofdoc|> TXT Formatter
├── datasetSplitter.ts                  # Master DatasetSplitter Orchestrator & Facade API
└── index.ts                            # Export Index File
```

### ⚡ Two-Pass High-Performance Streaming

1. **Pass 1 (Scanning)**: Counts total document lines $N$ in `corpus.jsonl` in a single streaming pass.
2. **Deterministic Shuffling**: Generates an array of indices $0..N-1$ and performs an in-place Fisher-Yates shuffle using **Mulberry32 PRNG** ($O(N)$ 32-bit integer array requiring only $\sim 4\text{ MB}$ RAM for $1,000,000$ documents).
3. **Pass 2 (Streaming Write)**: Reads lines from `corpus.jsonl` line-by-line and streams them directly into open file handles for `train`, `validation`, and `test` splits.

---

## 📁 Output Directory Structure (`output/datasets/`)

| File Path | Description |
| :--- | :--- |
| `output/datasets/train.jsonl` | Canonical 90% training split in complete JSONL document format. |
| `output/datasets/validation.jsonl` | Canonical 5% validation split in complete JSONL document format. |
| `output/datasets/test.jsonl` | Canonical 5% test split in complete JSONL document format. |
| `output/datasets/train.txt` | Plain-text training split separated by `<|endofdoc|>`. |
| `output/datasets/validation.txt` | Plain-text validation split separated by `<|endofdoc|>`. |
| `output/datasets/test.txt` | Plain-text test split separated by `<|endofdoc|>`. |
| `output/datasets/split_manifest.json` | Manifest containing seed, SHA-256 corpus hash, ratios, counts, and generated paths. |
| `output/datasets/split_report.json` | Performance report containing document counts, processing time, warnings, and errors. |

---

## 📄 Plain-Text TXT Format Specification

TXT files extract only document text content, stripping out metadata, IDs, titles, and source information.

Documents are strictly delimited using `<|endofdoc|>`:

```text
Python is a high-level programming language.

<|endofdoc|>

Lists are mutable sequence data structures.

<|endofdoc|>
```

---

## 💻 CLI Usage

```bash
# Run dataset splitting with default settings (90% train, 5% val, 5% test, seed=42):
npm run split:dataset

# Run with custom input, output, ratios, and seed:
npm run split:dataset -- --input output/corpus/corpus.jsonl --output output/datasets --train-ratio 0.80 --validation-ratio 0.10 --test-ratio 0.10 --seed 1337
```

### CLI Command Options

- `--input`: Path to input corpus JSONL file (default: `output/corpus/corpus.jsonl`).
- `--output`: Output directory path (default: `output/datasets`).
- `--train-ratio`: Training set proportion (default: `0.90`).
- `--validation-ratio`: Validation set proportion (default: `0.05`).
- `--test-ratio`: Test set proportion (default: `0.05`).
- `--seed`: Integer seed for deterministic PRNG (default: `42`).
- `--shuffle` / `--no-shuffle`: Toggle deterministic shuffling before split (default: `true`).

---

## 🔌 API Usage

```typescript
import { DatasetSplitter } from 'crawler';

const splitter = new DatasetSplitter();

// Execute complete dataset splitting process:
const { manifest, report } = await splitter.splitCorpus({
  inputPath: 'output/corpus/corpus.jsonl',
  outputDir: 'datasets',
  trainRatio: 0.90,
  validationRatio: 0.05,
  testRatio: 0.05,
  seed: 42,
  shuffle: true,
});

console.log(`Split completed: ${manifest.trainCount} train documents written.`);
```
