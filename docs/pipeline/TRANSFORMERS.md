# Stage 3: Transformers Specification & User Guide

The **Transformers Engine** is Stage 3 of the AI data pipeline. It reads structured extraction output from Stage 2 (`output/extracted/`) and converts them into standardized, formatted, high-quality, LLM-ready training documents exported as JSONL (`output/transformed/`).

---

## 1. 🐙 GitHub Transformer (`transform:github`)

Converts structured GitHub repository extraction records into single-line JSONL training documents (`output/transformed/github.jsonl`).

### Command Usage:
```bash
# Transform all extracted GitHub datasets in output/extracted/github/:
npm run transform:github

# Custom input/output directories:
npm run transform:github -- output/extracted/github output/transformed/github
```

### Transformation & Noise Filtering Rules:
* 🚫 Rejects binary files (`category === 'binary'` or `.png`, `.jpg`, `.wasm`, `.zip`).
* 🚫 Rejects generated build artifacts (`category === 'generated'` or `.map`, `dist/`, `build/`).
* 🚫 Rejects lockfiles (`package-lock.json`, `pnpm-lock.yaml`, `yarn.lock`).
* 🚫 Rejects vendored dependencies (`node_modules/`, `vendor/`, `third_party/`).
* 🚫 Rejects empty code strings or oversized files (`> 500KB`).
* ✅ Preserves exact indentation, code formatting, and markdown structure.
* ✅ Formats repository header, README section, and source file code blocks.

### JSONL Schema Structure:
```json
{
  "id": "github-vitejs-vite",
  "source": "github",
  "repository": "vitejs/vite",
  "language": "TypeScript",
  "license": "MIT",
  "text": "Repository:\nvitejs/vite\n\nDescription:\n...\n\nPrimary Language:\nTypeScript\n\nREADME\n...\n\nImportant Source Files\n\nPath:\nsrc/node/index.ts\n\nLanguage:\nTypeScript\n\nCode:\n...",
  "metadata": {
    "transformedAt": "2026-08-06T15:11:10.000Z",
    "totalFilesIncluded": 2381,
    "totalLines": 163751,
    "estimatedTokens": 1212150
  }
}
```

* **Output Location**: `output/transformed/github/{slug}.jsonl` and `output/transformed/github.jsonl`.

---

## 2. 📚 Documentation Transformer (`transform:doc`)

Converts structured documentation extraction records from `output/extracted/documentation/` into single-line JSONL training documents (`output/transformed/documentation.jsonl`).

### Command Usage:
```bash
# Transform all extracted documentation datasets:
npm run transform:doc

# Custom input/output directories:
npm run transform:doc -- output/extracted/documentation output/transformed/documentation
```

### Noise Filtering & Preservation Rules:
* 🚫 Rejects UI navigation (`navigation`), sidebars (`sidebar`), and footers (`footer`).
* 🚫 Rejects noisy meta text ("Edit this page on GitHub", "Was this page helpful?", copyright notices, ads).
* ✅ Preserves headings, explanations, API signatures, parameter tables, code examples (`example`, `tutorial`), and callouts (`warning`, `tip`).

### JSONL Schema Structure:
```json
{
  "id": "doc-app_use",
  "source": "documentation",
  "title": "app.use()",
  "url": "https://expressjs.com/api.html#app.use",
  "text": "Source:\nExpress Documentation\n\nTitle:\napp.use()\n\nURL:\nhttps://expressjs.com/api.html#app.use\n\n## app.use([path,] callback [, callback...])\n\nMounts the specified middleware function...\n\nExample:\n```js\napp.use(express.json());\n```",
  "metadata": {
    "transformedAt": "2026-08-06T15:27:54.000Z",
    "totalSectionsIncluded": 4,
    "totalLines": 140,
    "estimatedTokens": 450
  }
}
```

* **Output Location**: `output/transformed/documentation/{slug}.jsonl` and `output/transformed/documentation.jsonl`.

---

## 3. 💬 Stack Overflow Transformer (`transform:stack`)

Converts extracted Stack Overflow Q&A threads from `output/extracted/stackoverflow/` into conversational prompt-response training documents (`output/transformed/stackoverflow.jsonl`).

### Command Usage:
```bash
# Transform all extracted Stack Overflow Q&A datasets:
npm run transform:stack

# Custom input/output directories:
npm run transform:stack -- output/extracted/stackoverflow output/transformed/stackoverflow
```

### Noise Filtering & Preservation Rules:
* 🚫 Rejects platform metadata (vote counts, reputation scores, timestamps, edit signatures, share links).
* 🚫 Rejects promotional ads, related post links, and navigation bars.
* ✅ Preserves Question title/body, Accepted Answer (`is_accepted === true`) or top community answer, code blocks with language tags, and key comments.

### JSONL Schema Structure:
```json
{
  "id": "stack-1049800",
  "source": "stackoverflow",
  "questionId": 1049800,
  "title": "How do I debounce a function in JavaScript?",
  "tags": ["javascript", "debounce"],
  "text": "Question\n\nHow do I debounce a function in JavaScript?\n\nTags:\njavascript, debounce\n\nAccepted Answer\n\nUse setTimeout and clearTimeout...\n\nCode\n\n```js\nfunction debounce() {}\n```",
  "metadata": {
    "transformedAt": "2026-08-06T15:48:25.000Z",
    "totalAnswersIncluded": 1,
    "totalCodeBlocksIncluded": 1,
    "totalLines": 25,
    "estimatedTokens": 180
  }
}
```

* **Output Location**: `output/transformed/stackoverflow/{question_id}.jsonl` and `output/transformed/stackoverflow.jsonl`.

---

## 4. 🌐 Wikipedia Transformer (`transform:wiki`)

Converts extracted Wikipedia articles from `output/extracted/wikipedia/` into clean factual training documents (`output/transformed/wikipedia.jsonl`).

### Command Usage:
```bash
# Transform all extracted Wikipedia article datasets:
npm run transform:wiki

# Custom input/output directories:
npm run transform:wiki -- output/extracted/wikipedia output/transformed/wikipedia
```

### Noise Filtering & Preservation Rules:
* 🚫 Rejects citation numbers (`[1]`, `[citation needed]`, `[note 1]`), edit markers (`[edit]`), and lat/long coordinates.
* 🚫 Rejects noise sections ("References", "See also", "External links", "Further reading", "Notes", "Categories").
* ✅ Preserves Article Title, Summary/Lead paragraphs, Section headings (`## History`), 2D data tables, and bullet lists.

### JSONL Schema Structure:
```json
{
  "id": "wiki-operating_system",
  "source": "wikipedia",
  "title": "Operating System",
  "url": "https://en.wikipedia.org/wiki/Operating_system",
  "text": "Title\n\nOperating System\n\nSummary\n\nAn operating system (OS) is system software...\n\n## History\n\nEarly computers...",
  "metadata": {
    "transformedAt": "2026-08-06T15:52:00.000Z",
    "totalSectionsIncluded": 5,
    "totalTablesIncluded": 1,
    "totalLines": 80,
    "estimatedTokens": 400
  }
}
```

* **Output Location**: `output/transformed/wikipedia/{slug}.jsonl` and `output/transformed/wikipedia.jsonl`.

---

## 5. 📚 Books Transformer (`transform:books`)

Converts structured textbook chapters, monographs, and public-domain literature into pre-training JSONL records with exact token and character accounting.

### Command Usage:
```bash
# Transform all extracted books in output/extracted/books/:
npm run transform:books

# Custom input/output directories:
npm run transform:books -- output/extracted/books output/transformed/books
```

### Pre-Training Formatting & Noise Filtering:
* 🚫 Rejects publisher boilerplate, copyright disclaimers, transcriber's notes, and table of contents duplicates.
* ✅ Structures chapters into hierarchical markdown headings (`# Book Title`, `## Chapter`, `### Section`).
* ✅ Computes exact character counts, word counts, and estimated tokens ($chars / 4$).

### JSONL Schema Structure:
```json
{
  "id": "book-calculus_volume_1",
  "source": "books",
  "title": "Calculus Volume 1",
  "author": "OpenStax Authors",
  "category": "Mathematics",
  "url": "https://openstax.org/books/calculus-volume-1/pages/1-introduction",
  "text": "# Calculus Volume 1\n\nBy OpenStax Authors\n\n## Chapter 1: Functions and Graphs\n\n### 1.1 Review of Functions\n\nCalculus is the mathematics of change...",
  "metadata": {
    "transformedAt": "2026-08-17T09:20:00.000Z",
    "totalChaptersIncluded": 6,
    "format": "pdf",
    "license": "CC BY 4.0",
    "charCount": 854200,
    "wordCount": 142000,
    "estimatedTokens": 213550
  }
}
```

* **Output Location**: `output/transformed/books/{slug}.jsonl` and `output/transformed/books/books.jsonl`.

---

## 6. 🤖 Reddit Transformer (`transform:reddit`)

Transforms extracted Reddit discussions into natural pre-training documents and instruction-tuning Q&A pairs without manufactured textbook artificiality.

### Command Usage:
```bash
# Transform all extracted Reddit records in output/extracted/reddit/:
npm run transform:reddit

# Custom input/output directories:
npm run transform:reddit -- output/extracted/reddit output/transformed/reddit
```

### Pre-Training Natural Document Formatting:
```text
TITLE:
Why does FlashAttention-2 optimize memory throughput?

BODY:
I am reading the FlashAttention-2 paper and trying to understand how the forward pass partitions the Q, K, and V matrices...

DISCUSSION:
FlashAttention-2 achieves higher FLOPs utilization by splitting the sequence length dimension instead of batch and heads...
```

### JSONL Schema Structure:
```json
{
  "id": "reddit-machinelearning-deep-101",
  "source": "reddit",
  "plugin": "reddit",
  "title": "Why does FlashAttention-2 optimize memory throughput?",
  "subreddit": "MachineLearning",
  "url": "https://reddit.com/r/MachineLearning/comments/deep-101",
  "text": "TITLE:\nWhy does FlashAttention-2 optimize memory throughput?\n\nBODY:\nI am reading the FlashAttention-2 paper...\n\nDISCUSSION:\nFlashAttention-2 achieves...",
  "formatType": "pretraining_natural",
  "metadata": {
    "transformedAt": "2026-08-17T10:30:00.000Z",
    "author": "ai_researcher",
    "score": 85,
    "numComments": 14,
    "compositeQualityScore": 0.72,
    "substanceScore": 0.75,
    "discussionScore": 0.68,
    "codeTechnicalScore": 0.60,
    "languageFluencyScore": 0.85,
    "charCount": 1840,
    "wordCount": 290,
    "estimatedTokens": 460
  }
}
```

* **Output Location**: `output/transformed/reddit/{subreddit}.jsonl` and `output/transformed/reddit.jsonl`.

---

## 7. 🌐 Common Crawl Adapter & Corpus Transformation

Common Crawl documents are parsed, cleaned, and formatted into clean JSONL records with SHA-256 text hashes directly in the stream, and transformed into universal `CorpusDocument` entries via `CommonCrawlAdapter`.

### JSONL Schema Structure:
```json
{
  "id": "cc-cc-main-2025-51-a1b2c3d4e5f67890",
  "source": "commoncrawl",
  "plugin": "commoncrawl",
  "title": "Quantum Error Correction Principles",
  "url": "https://example.edu/research/quantum-computing-lecture",
  "language": "English",
  "text": "Quantum error correction protects quantum information from decoherence...",
  "textHash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "qualityScore": 0.76,
  "crawlId": "CC-MAIN-2025-51",
  "metadata": {
    "crawledAt": "2025-01-15T08:20:00.000Z",
    "charCount": 3840,
    "wordCount": 612,
    "estimatedTokens": 960,
    "shardFile": "cc_shard_00001.jsonl"
  }
}
```

* **Output Location**: `output/raw/commoncrawl/cc_shard_00001.jsonl`, etc.

---

## 8. 📦 DevDocs Transformer (`transform:devdocs`)

Transforms extracted DevDocs articles into structured training documents with language-aware Line 1 provenance headers, metadata extraction, live token counting, and rich technology breakdown reporting.

### Command Usage:
```bash
# Transform all extracted DevDocs records in output/extracted/devdocs/:
npm run transform:devdocs
```

### Line 1 Language-Aware Header Formatting:
Every transformed document injects a single-line provenance comment header on Line 1:
```text
// devdocs/react/hooks/useState.md
# useState

`useState` is a React Hook that lets you add a state variable to your component...
```

For Python / Bash files, it automatically uses `#`:
```text
# devdocs/python~3.12/library/asyncio.md
# asyncio — Asynchronous I/O

asyncio is a library to write concurrent code using the async/await syntax...
```

### JSONL Schema Structure:
```json
{
  "id": "devdocs-react-hooks-usestate",
  "source": "devdocs",
  "title": "useState",
  "technology": "React",
  "version": "18.3.1",
  "text": "// devdocs/react/hooks/useState.md\n# useState\n\n`useState` is a React Hook...",
  "metadata": {
    "slug": "react",
    "path": "hooks/useState",
    "name": "React",
    "release": "18.3.1",
    "homeUrl": "https://react.dev",
    "totalLines": 142,
    "estimatedTokens": 420,
    "crawledAt": "2026-08-17T23:00:00.000Z"
  }
}
```

* **Output Location**: Saved to `output/transformed/devdocs.jsonl`.

---

## 8. 🧩 Competitive Programming Transformer (`transform:cp`)

Formats extracted algorithmic problem records into structured markdown training documents with Line 1 provenance headers (`// cp/{source}/{category}/{title}.md`), problem specifications, constraint lists, test cases, and reference implementations.

### Command Usage:
```bash
# Transform all extracted CP datasets into output/transformed/cp.jsonl:
npm run transform:cp
```

### Provenance Line 1 Header & Formatting Example:
```text
// cp/cses/graph_algorithms/shortest_routes_i.md
# Problem: Shortest Routes I

## Category
Graph Algorithms

## Difficulty
HARD

## Problem Description
There are n cities and m flight connections between them. Your task is to determine the length of the shortest route from Syrjälä (city 1) to every other city.

## Input Specification
The first line has two integers n and m: the number of cities and flight connections.

## Constraints
- 1 <= n <= 10^5
- 1 <= m <= 2 * 10^5

## Examples
### Example 1
#### Input
```text
3 4
1 2 6
1 3 2
3 2 3
1 3 4
```
#### Output
```text
0 5 2
```

## Complexity Analysis
- **Time Complexity:** O((V + E) log V)
- **Space Complexity:** O(V + E)

## Reference Implementation
```cpp
#include <iostream>
#include <vector>
#include <queue>

using namespace std;
// ...
```
```

* **Output Location**: Saved to `output/transformed/cp.jsonl`.

---

## 🧪 Testing

Run all unit test suites across all transformers:
```bash
npx vitest run tests/transformers/
```


