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
│   └── wikipediaAdapter.ts              # Wikipedia article adapter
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
