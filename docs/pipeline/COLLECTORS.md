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
* **Central Seeds List**: Edit [`src/plugins/wikipedia/seeds.json`](file:///Users/engmare/personal-projects/crawler/src/plugins/wikipedia/seeds.json) to configure default seed topics.
* **`seeds`**: Comma-separated list of Wikipedia seed topics or URLs, or path to custom JSON file.
* **`maxPages`**: Maximum articles to collect per seed (default `50`).
* **`maxDepth`**: BFS link hop depth limit (default `3`).
* **`--fresh`**: Ignores cached checkpoints and starts a clean crawl.
* **Output Location**: Saved to `output/wikipedia/{seed}.json`.

---

## 🧪 Testing

Run all unit test suites across all collectors:
```bash
npx vitest run
```
