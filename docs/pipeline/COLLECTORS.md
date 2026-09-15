# Stage 1 Collectors Guide

This guide explains how to run the Stage 1 Collectors for **GitHub**, **Documentation Sites**, and **Stack Overflow**.

---

## 1. 🐙 GitHub Collector (`collect:github`)

Downloads raw source code files and directory trees from GitHub repositories.

### Command Usage:
```bash
# Collect default repositories listed in src/plugins/github/repos.json:
npm run collect:github

# Collect a specific repository (e.g. facebook/react):
npm run collect:github -- facebook/react
```

### Options & Features:
* **Central Repo List**: Edit [`src/plugins/github/repos.json`](file:///Users/engmare/personal-projects/crawler/src/plugins/github/repos.json) to add default repositories.
* **Token Scaling**: Set `GITHUB_TOKEN="your_token"` to automatically scale concurrency to 15 workers.
* **Output Location**: Saved to `output/github/{owner}_{repo}.json`.

---

## 2. 📚 Documentation Collector (`collect:doc`)

Crawls and ingests raw HTML documentation pages, titles, headers, and link graphs via BFS crawling.

### Command Usage:
```bash
# Crawl a specific documentation website:
npm run collect:doc -- https://react.dev 500 5 --fresh

# Crawl Next.js Documentation (path-scoped):
npm run collect:doc -- https://nextjs.org/docs 50000 20 --fresh

# Batch crawl all websites listed in src/plugins/documentation/docs.json:
npm run collect:doc
```

### Parameters:
```bash
npm run collect:doc -- <seedUrl> [maxPages] [maxDepth] [--fresh]
```
* **`seedUrl`**: Target seed URL or path to custom JSON file.
* **`maxPages`**: Maximum pages to crawl (default `50`).
* **`maxDepth`**: Link hop depth (default `5`).
* **`--fresh`**: Ignores cached checkpoints and starts a clean crawl.
* **Output Location**: Saved to `output/documentation/{domain}.json`.

---

## 3. 💬 Stack Overflow Collector (`collect:stack`)

Fetches raw questions, accepted answers, all answers, answer bodies, comments, and author metadata for specific technical tags.

### Command Usage:
```bash
# Collect questions for default tags (reactjs, typescript, python, node.js, docker, postgresql):
npm run collect:stack

# Collect custom tags (e.g. 500 questions for reactjs, typescript, and docker):
npm run collect:stack -- reactjs,typescript,docker 500

# Force a clean crawl:
npm run collect:stack -- reactjs,typescript,docker 500 --fresh
```

### Parameters:
```bash
npm run collect:stack -- <tags> [maxQuestions] [--fresh]
```
* **Central Tags List**: Edit [`src/plugins/stackoverflow/tags.json`](file:///Users/engmare/personal-projects/crawler/src/plugins/stackoverflow/tags.json) to configure default tags.
* **`tags`**: Comma-separated list of Stack Overflow tags (e.g. `reactjs,python,docker`) or path to custom JSON file.
* **`maxQuestions`**: Maximum questions to collect per tag (default `100`).
* **`--fresh`**: Ignores cached checkpoints and starts a clean crawl.
* **API Key (Optional)**: Set `STACK_EXCHANGE_KEY="your_key"` to increase daily quota from 300 to 10,000 requests/day and unlock collection beyond 2,500 questions/tag.
* **Output Location**: Saved to `output/stackoverflow/{tag}.json`.

---

## 4. 🌐 Wikipedia Collector (`collect:wiki`)

Crawls Wikipedia articles starting from seed topics, saving raw HTML, infobox HTML, category lists, references, MediaWiki revision IDs, and internal `/wiki/` article links.

### Command Usage:
```bash
# Collect default seed topics listed in src/plugins/wikipedia/seeds.json:
npm run collect:wiki

# Collect specific seed topics (500 pages per seed, depth limit 3):
npm run collect:wiki -- "Artificial intelligence,Machine learning" 500 3

# Force a clean crawl ignoring checkpoints:
npm run collect:wiki -- "Artificial intelligence" 1000 3 --fresh
```

### Parameters:
```bash
npm run collect:wiki -- <seeds> [maxPages] [maxDepth] [--fresh]
```
* **Central Seeds List**: Edit [`config/json/wikipedia.json`](file:///Users/engmare/personal-projects/crawler/config/json/wikipedia.json) to configure default seed topics.
* **`seeds`**: Comma-separated list of Wikipedia seed topics or URLs, or path to custom JSON file.
* **`maxPages`**: Maximum articles to collect per seed (default `50`).
* **`maxDepth`**: BFS link hop depth limit (default `3`).
* **`--fresh`**: Ignores cached checkpoints and starts a clean crawl.
* **Output Location**: Saved to `output/raw/wikipedia/{seed}.json`.

### 4.1. ⚡ Wikipedia Bulk Dump Streamer (`collect:wiki:dump`)

High-throughput, single-pass streaming engine that downloads and decompresses the official Wikimedia XML archive (`enwiki-latest-pages-articles.xml.bz2`) in real-time RAM chunks, filtering for STEM & Computer Science theory with zero 100 GB local disk decompression.

#### Command Usage:
```bash
# Stream and extract STEM & technical Wikipedia articles:
npm run collect:wiki:dump
```

#### Configuration Reference ([`config/json/wikipedia_dump.json`](file:///Users/engmare/personal-projects/crawler/config/json/wikipedia_dump.json)):
```json
{
  "dumpUrl": "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2",
  "localDumpPath": "",
  "targetTokens": 100000000,
  "maxArticles": 100000,
  "shardSize": 10000,
  "minCharLength": 400,
  "filterStemOnly": true,
  "includeCategories": [
    "computer", "software", "programming", "algorithm", "data structure",
    "mathematics", "algebra", "calculus", "geometry", "physics", "quantum",
    "cryptograph", "network", "operating system", "artificial intelligence",
    "machine learning", "deep learning", "database", "distributed",
    "cloud computing", "compiler", "electronics", "information theory", "logic"
  ],
  "outputDir": "output/transformed/wikipedia_dump"
}
```

#### Key Architecture Features:
* **Single-Pass Stream Decompression:** Uses `unbzip2-stream` to decompress and parse `<page>` XML blocks incrementally without memory spikes.
* **Smart Heuristic & Namespace Filtering:** Automatically rejects non-article namespaces (`<ns>0</ns>` only), redirects (`<redirect>`), disambiguation pages, lists, and stubs ($< 400$ chars).
* **STEM & Technical Category Filter:** Isolates Computer Science, Mathematics, Physics, Engineering, Cryptography, and AI while stripping pop culture, sports, and trivia.
* **Wikitext-to-Markdown Cleaner:** Converts headers (`== Section ==` $\rightarrow$ `## Section`), strips infoboxes/templates (`{{...}}`), cleans `<ref>` citations, and injects Line 1 provenance headers (`// wikipedia/Computer_science.md`).
* **Rolling Shard JSONL Writer:** Saves ready-to-train pre-training documents directly to `output/transformed/wikipedia_dump/wiki_shard_00001.jsonl`, etc.
* **Corpus Bridge:** Directly ingested by `WikipediaAdapter` during `npm run build:corpus`.

---

## 5. 📚 Books Collector & Discovery Engine (`collect:books` & `books:discover`)

Harvests and ingests full-length books, academic textbooks, monographs, and multi-volume masterworks from sources including Project Gutenberg, OpenStax, LibreTexts, and Standard Ebooks.

### Command Usage:
```bash
# 1. Run Tag-Driven Fast API Discovery to discover new textbooks & masterworks:
npm run books:discover

# Fast discovery by specific academic tags:
npm run books:discover -- --tag computer-science,physics,math,economics

# Fast discovery with clean cache:
npm run books:discover -- --clean-cache

# 2. Append newly discovered books to master catalog:
npm run books:append

# 3. Ingest and download all books listed in config/json/books.json:
npm run collect:books

# Force redownload of all books ignoring cache:
npm run collect:books -- --force
```

### Parameters & Configuration:
* **Configuration Files**:
  - Discovery: [`config/json/book_discovery.json`](file:///Users/engmare/personal-projects/crawler/config/json/book_discovery.json) (Tags, Providers, Timeout, Concurrency).
  - Books Catalog: [`config/json/books.json`](file:///Users/engmare/personal-projects/crawler/config/json/books.json) (Curated URL seeds and local file paths).
* **Multi-Adapter Support**:
  - **`GutendexAdapter`**: Sub-second Gutenberg JSON API queries for direct `.txt.utf-8` and `.epub`.
  - **`OpenStaxAdapter`**: College-level PDF and HTML textbook harvesting.
  - **`LibreTextsAdapter`**: Cross-domain open textbook network crawler.
  - **`StandardEbooksAdapter`**: Clean, high-typography public domain EPUB feeds.
* **Output Location**: Saved to `output/raw/books/{category}/{slug}.{ext}`.

---

## 6. 🤖 Reddit Collector (`collect:reddit`)

Streams technical, academic, and scientific Reddit discussions using open zero-authentication NLP archives and streaming endpoints without WAF blocks or API keys.

### Command Usage:
```bash
# Collect discussions for all subreddits configured in config/json/reddit.json:
npm run collect:reddit

# Custom configuration file:
npm run collect:reddit -- config/custom_reddit.json
```

### Parameters & Configuration:
* **Configuration File**: [`config/json/reddit.json`](file:///Users/engmare/personal-projects/crawler/config/json/reddit.json).
* **Target Subreddits**: `MachineLearning`, `LocalLLaMA`, `AskScience`, `programming`, `math`, `physics`, `philosophy`, `explainlikeimfive`, `python`, `rust`, etc.
* **Output Location**: Saved to `output/raw/reddit/{subreddit}.json`.

---

## 7. 🌐 Common Crawl Ingestion Engine (`collect:cc`)

High-throughput WET stream ingestion engine designed for scaling pre-training data to **500M–2B+ tokens** (ideal for RunPod cloud instances with 8–32 concurrent workers).

### Command Usage:
```bash
# Standard execution (reads config/json/commoncrawl.json):
npm run collect:cc

# RunPod cloud execution with custom concurrency and token targets:
npm run collect:cc -- --concurrency 16 --target-tokens 500000000 --max-files 25
```

### Parameters & Configuration:
* **Configuration File**: [`config/json/commoncrawl.json`](file:///Users/engmare/personal-projects/crawler/config/json/commoncrawl.json).
* **Dual Termination Criteria**: Stops when **either** `targetTokens` (e.g. 500M) OR `maxWetFiles` (e.g. 25) is reached.
* **Stream-Level Quality Scoring**:
  - **Soft Quality Signals**: Tables, lists, code, and math symbols feed into a composite `qualityScore >= 0.45` rather than being discarded.
  - **Hard Filters**: Rejects corrupted UTF-8, $< 250$ chars, $> 35\%$ link density, and $> 35\%$ repetitive spam loops.
  - **Boilerplate Stripper**: Removes cookie walls (*"Accept all cookies"*), copyright notices, and newsletter popups.
* **Document Hashing**: Generates SHA-256 `textHash` on every retained document for exact deduplication.
* **Output Location**: Saved to rolling shards `output/raw/commoncrawl/cc_shard_00001.jsonl`, etc.

---

## 8. 📦 DevDocs Harvester (`collect:devdocs`)

High-throughput, zero-scraping documentation harvester that downloads pre-compiled, pristine API and reference databases across 85+ developer technologies directly from CDN JSON archives without client-side hydration traps or rate limits.

### Command Usage:
```bash
# Collect all technologies configured in config/json/devdocs.json:
npm run collect:devdocs
```

### Parameters & Configuration:
* **Configuration File**: [`config/json/devdocs.json`](file:///Users/engmare/personal-projects/crawler/config/json/devdocs.json).
* **Target Technologies**: 85+ premier stacks (React, TypeScript, Python 3.12, Rust, Go, C++, Linux Man pages, Ansible, Tailwind CSS, PyTorch, Docker, Kubernetes, etc.).
* **Key Features**:
  * **Automatic Slug Resolution**: Automatically detects unversioned queries (e.g. `"django"` $\rightarrow$ `"django~5.1"`, `"pytorch"` $\rightarrow$ `"pytorch~2.9"`).
  * **Incremental Caching**: Compares manifest `mtime` modification timestamps to skip already-downloaded archives with zero network overhead.
  * **Auto-Retries**: Automatic 3x exponential backoff retries on transient network timeouts.
* **Output Location**: Saved to `output/raw/devdocs/{slug}.json`.

---

## 9. 🧩 Competitive Programming & Algorithmic Reasoner (`collect:cp`)

High-throughput algorithmic problem ingestion engine designed to harvest **50M+ tokens** of competition problem sets, asymptotic complexity analysis, formal mathematical proofs, and multi-language solutions.

### Command Usage:
```bash
# Ingest all configured competitive programming datasets & streaming repositories:
npm run collect:cp
```

### Parameters & Configuration ([`config/json/cp.json`](file:///Users/engmare/personal-projects/crawler/config/json/cp.json)):
```json
{
  "targetTokens": 50000000,
  "sources": ["cses", "cp-algorithms", "project-euler", "github-algorithms"],
  "concurrency": 4,
  "requestTimeoutMs": 60000,
  "outputDir": "output/raw/cp",
  "transformedOutputPath": "output/transformed/cp.jsonl"
}
```

### Ingestion Components & Curated Repositories:
1. **University Problem Sets:**
   * **CSES Problem Set:** 400 problems across 10 categories (Dynamic Programming, Graph Algorithms, Range Queries, Tree Algorithms, Strings, Math, Geometry).
   * **Project Euler:** Mathematical coding and computational number theory series (1–850+).
   * **CP-Algorithms:** 200+ algorithm guides with formal correctness proofs, asymptotic time/space bounds, and reference implementations.
2. **Streaming Algorithmic Repositories (50M+ Tokens):**
   * **`TheAlgorithms` Org (12 Languages):** Python, C++, Java, Rust, Go, JavaScript, C, C#, Kotlin, Swift, Scala, Dart.
   * **`neetcode-gh/leetcode`:** Blind 75 & NeetCode 150 problem patterns across Python, C++, Java, Rust, Go, and TypeScript.
   * **`kamyu104/LeetCode-Solutions` & `LintCode`:** 3,000+ problem statements with optimal time/space complexity analysis.
   * **`doocs/leetcode` & `halfrost/LeetCode-Go`:** Multi-language solutions and detailed thought process breakdowns.
   * **`cheran-senthil/PyRival`:** Ultra-fast Olympiad algorithms (Dinic's Max Flow, 2-SAT, NTT, Treaps).
   * **`williamfiset/Algorithms` & `OpenGenus/cosmos`:** Comprehensive data structure implementations and 1,000+ multi-language algorithms.
   * **`jwasham/coding-interview-university`:** Core systems architecture, CPU memory, and complexity theory.
3. **Key Architecture Features:**
   * **Zero-Accumulation Zip Streaming:** Streams zipballs in-memory directly from CDN, extracts source files, and releases memory immediately.
   * **Token Safety Ceiling:** Continuously measures tokens ($chars / 4$) and halts when `targetTokens` (e.g. 50,000,000) is reached.
* **Output Location**: Saved to `output/raw/cp/*.json`.

---

## 🧪 Testing

Run all unit test suites across all collectors:
```bash
npx vitest run
```


