# 🏛️ Generic Corpus Builder Subsystem

The **Generic Corpus Builder** (`src/corpus/`) is a Stage 5 training pipeline module positioned immediately after dataset validation.

```
Collector ➔ Extractor ➔ Transformer ➔ Validator ➔ [ CORPUS BUILDER ] ➔ Tokenizer ➔ Training
```

---

## 🏗️ Architecture

```text
src/corpus/
├── types/                              # Universal Corpus Schema (CorpusDocument) & Metadata
│   └── index.ts
├── config/                             # CorpusBuilder Configuration & Defaults
│   ├── corpusConfig.ts
│   └── corpusConfigLoader.ts
├── adapters/                           # Adapter Pattern Subsystem
│   ├── adapterInterface.ts             # CorpusAdapter<T> interface contract
│   ├── adapterRegistry.ts              # Dynamic Adapter Registry
│   ├── githubAdapter.ts                # GitHub repository/file adapter
│   ├── docsAdapter.ts                  # Documentation adapter
│   ├── stackoverflowAdapter.ts          # Stack Overflow Q&A adapter
│   ├── wikipediaAdapter.ts              # Wikipedia article adapter
│   ├── booksAdapter.ts                  # Books & Academic Textbooks adapter
│   ├── redditAdapter.ts                 # Reddit discussions & Q&A adapter
│   ├── devdocsAdapter.ts                # DevDocs API & reference docs adapter
│   └── commonCrawlAdapter.ts            # Common Crawl web documents adapter
├── storage/                            # Dynamic Discovery & JSONL Stream Writer
│   ├── reader.ts                       # Dynamic file discovery (output/validated/*.jsonl)
│   └── writer.ts                       # Stream writer saving output/corpus/corpus.jsonl
├── engine/                             # Core Execution Engine & Pipeline
│   ├── corpusEngine.ts                 # Adapter mapping & resilient record processing
│   └── corpusPipeline.ts               # Execution sequence
├── corpusBuilder.ts                    # Master Orchestrator & Facade API
└── index.ts                            # Module Export Index
```

---

## 📄 Universal Corpus Document Schema (`CorpusDocument`)

```json
{
  "id": "github-vitejs-vitejs-vite-readme-md",
  "source": "github",
  "plugin": "github",
  "title": "vitejs/vite - README.md",
  "language": "Markdown",
  "text": "# Vite\nNext generation frontend tooling...",
  "metadata": {
    "repository": "vitejs/vite",
    "license": "MIT",
    "stars": 65000,
    "transformedAt": "2026-08-06T15:36:58.000Z"
  }
}
```

---

## 💻 Command Usage

```bash
# Merge all validated datasets in output/validated/ into output/corpus/corpus.jsonl:
npm run build:corpus

# Custom input directory and output corpus path:
npm run build:corpus -- custom/validated custom/corpus/corpus.jsonl
```

---

## 📊 Live Corpus Build Output (`output/corpus/corpus.jsonl`)

* **Total Training Documents**: **14,925 documents**
* **Corpus Size**: **135.8 MB**
* **Breakdown**:
  * 📚 `documentation.jsonl`: 1,268 records (`DocsAdapter`)
  * 🐙 `github.jsonl`: 2,555 records (`GitHubAdapter`)
  * 💬 `stackoverflow.jsonl`: 10,762 records (`StackOverflowAdapter`)
  * 🌐 `wikipedia.jsonl`: 322 records (`WikipediaAdapter`)

---

## 📦 Release Bundle Artifacts (`output/corpus/`)

| Artifact File | Description |
| :--- | :--- |
| **`corpus.jsonl`** | The complete, immutable release dataset containing all deduplicated training documents. |
| **`manifest.json`** | Release metadata: version (`1.0.0`), UTC timestamp, total document count, SHA-256 hash checksum, and release status (`IMMUTABLE_RELEASE`). |
| **`statistics.json`** | Aggregate volume metrics: total documents, total character count, total word count, average document length. |
| **`source_breakdown.json`** | Distribution breakdown by data source (`github`, `documentation`, `stackoverflow`, `wikipedia`) with document counts and percentages. |
| **`license_report.json`** | Distribution count of document software/content licenses present in metadata (`MIT`, `Apache-2.0`, `CC-BY-SA-4.0`, etc.). |
| **`corpus_hash.txt`** | Text file containing the exact SHA-256 checksum hash of `corpus.jsonl` for checksum verification. |

