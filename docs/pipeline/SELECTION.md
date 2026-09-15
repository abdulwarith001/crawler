# 🎯 Source Selection & Token Budgeting Subsystem (`select:corpus`)

The **Source Selection Engine** (`src/selector/`) is Stage 3 of the pretraining pipeline. It consumes globally deduplicated datasets (`output/deduplicated/{source}.jsonl`), applies configurable soft token budgets per source and programming language, and produces balanced outputs (`output/selected/{source}.jsonl`) with transparent accounting in `selection_report.json`.

---

## 🗺️ Position in Pipeline

```text
output/transformed/ ──→ [validate] ──→ output/validated/
                                              ↓
                                          [dedup]
                                              ↓
                                   output/deduplicated/
                                              ↓
                                    ⭐ [select:corpus] ⭐
                                              ↓
                                     output/selected/
                                              ↓
                                      [split:dataset]
                                              ↓
                                       output/split/
                                              ↓
                                      [build:corpus]
                                              ↓
                                       output/final/
```

---

## ⚙️ Configuration (`config/json/selection.json`)

```json
{
  "sourceBudgets": {
    "github": 1600000000
  },
  "githubLanguageBudgets": {
    "Python": 250000000,
    "TypeScript": 220000000,
    "Java": 150000000,
    "C": 130000000,
    "C++": 120000000,
    "CSharp": 120000000,
    "Rust": 100000000,
    "Go": 100000000,
    "JavaScript": 100000000,
    "Markdown": 100000000,
    "Kotlin": 50000000,
    "JSON": 45000000,
    "YAML": 45000000,
    "Shell": 40000000,
    "SQL": 40000000,
    "Swift": 40000000,
    "HTML": 25000000,
    "CSS": 25000000,
    "Zig": 10000000,
    "OCaml": 10000000
  },
  "inputDir": "output/deduplicated",
  "outputDir": "output/selected",
  "reportOutputPath": "output/selected/selection_report.json"
}
```

---

## 🔑 Core Selection Semantics

### 1. Universal Soft-Budgeting (No Document Truncation)
* Documents are **always kept 100% complete**; never truncated mid-file.
* When accumulating documents up to a source or language budget:
  * Complete documents are added until the budget is reached.
  * If adding the next complete document reaches or crosses the budget ceiling, **it is included anyway** (the crossing document).
  * A document is **never skipped solely because it causes an overshoot**.

### 2. Automatic 100% Fallback for Unlisted Sources
* Any source **not explicitly defined** in `sourceBudgets` (e.g. `books`, `devdocs`, `wikipedia_dump`, `reddit`, `cp`, `commoncrawl`, `documentation`, `stackoverflow`) automatically has **100% of its available tokens selected**.

---

## 🔄 The 3-Tier GitHub Selection & Deficit Surplus Refill

To guarantee that your overall GitHub token target (e.g. 1.60B tokens) is met with the highest quality code while preserving language diversity, GitHub selection uses a 3-tier algorithm:

```text
Tier 1: Initial Configured Language Pass
├── Python, TypeScript, Java, C, Rust... select up to their sub-budgets.
└── If TypeScript only has 80M out of 220M → 140M Deficit added to Pool.
       ↓
Tier 1.5: Deficit Surplus Refill Pass (Starting from Top)
├── 1. Top of List (e.g. Python): Selects unchosen candidate documents.
│      If Python absorbs 100M, remaining Deficit = 40M.
├── 2. Next Language (e.g. Java): Continues absorbing remaining 40M.
│      Includes the complete crossing document (never truncates!).
└── 3. Deficit Pool Exhausted: Refill complete.
       ↓
Tier 2: Unlisted Languages Headroom Fill
└── Any leftover GitHub capacity up to 1.60B is filled by unlisted languages (PHP, Ruby, Lua, etc.).
```

### Tier Breakdown

1. **Tier 1 (Configured Language Allocations):**
   * Processes configured languages in `githubLanguageBudgets` in order.
   * If a language hits its budget, it selects complete documents up to that ceiling and saves remaining candidate documents in a reserve queue.
   * If a language falls short of its budget (e.g. `TypeScript` only has 80M out of 220M), it takes 100% of available documents and adds the unmet deficit (`140M tokens`) into the **Deficit Pool**.

2. **Tier 1.5 (Deficit Surplus Refill from Top):**
   * If `totalLanguageDeficit > 0`, the engine iterates through the configured languages **starting from the top of the list** (`Python`, `TypeScript`, `Java`, etc.).
   * Each top language that has unchosen reserve documents contributes additional complete documents, absorbing the deficit until the pool is exhausted.
   * If a top language exhausts its candidate documents before filling the deficit, it seamlessly cascades to the next language down the list.

3. **Tier 2 (Unlisted Languages Headroom Fill):**
   * If the overall GitHub token count is still below the configured source budget (`github: 1,600,000,000`), unlisted languages (`PHP`, `Ruby`, `Lua`, `Dart`, `Haskell`, `Elixir`, etc.) contribute complete documents to fill the remaining headroom.

---

## 💻 CLI Commands

```bash
# Run source selection using default config/json/selection.json:
npm run select:corpus

# Shortcut:
npm run select
```

---

## 📊 Transparent Accounting Manifest (`output/selected/selection_report.json`)

The selection manifest provides a complete audit trail of candidate counts, selected totals, overshoots, unmet deficits, and absorbed surplus:

```json
{
  "totalCandidateTokens": 10056000000,
  "totalCandidateDocuments": 4560000,
  "totalSelectedTokens": 3850000000,
  "totalSelectedDocuments": 1850000,
  "sources": {
    "github": {
      "source": "github",
      "configuredBudget": 1600000000,
      "candidateTokens": 8180000000,
      "candidateDocuments": 3074310,
      "selectedTokens": 1602450000,
      "selectedDocuments": 580210,
      "overshootTokens": 2450000,
      "totalDeficitTokens": 140000000,
      "totalSurplusRefilledTokens": 140000000,
      "languages": {
        "TypeScript": {
          "configuredBudget": 220000000,
          "candidateTokens": 80000000,
          "candidateDocuments": 25000,
          "selectedTokens": 80000000,
          "selectedDocuments": 25000,
          "overshootTokens": 0,
          "deficitTokens": 140000000
        },
        "Python": {
          "configuredBudget": 250000000,
          "candidateTokens": 1500000000,
          "candidateDocuments": 510000,
          "selectedTokens": 350410000,
          "selectedDocuments": 128620,
          "overshootTokens": 100410000,
          "absorbedSurplusTokens": 100410000,
          "absorbedSurplusDocuments": 33500
        },
        "Java": {
          "configuredBudget": 150000000,
          "candidateTokens": 900000000,
          "candidateDocuments": 310000,
          "selectedTokens": 189590000,
          "selectedDocuments": 65400,
          "overshootTokens": 39590000,
          "absorbedSurplusTokens": 39590000,
          "absorbedSurplusDocuments": 13700
        }
      }
    },
    "books": {
      "source": "books",
      "configuredBudget": null,
      "candidateTokens": 193000000,
      "candidateDocuments": 654,
      "selectedTokens": 193000000,
      "selectedDocuments": 654,
      "overshootTokens": 0
    }
  },
  "generatedAt": "2026-08-19T18:00:00.000Z"
}
```

### 📋 Manifest Field Reference

| Field | Level | Description |
| :--- | :--- | :--- |
| `totalDeficitTokens` | Source (`github`) | Total tokens that fell short across all configured languages. |
| `totalSurplusRefilledTokens` | Source (`github`) | Total tokens successfully redistributed into top configured languages. |
| `deficitTokens` | Language | Exact tokens this language fell short of its configured sub-budget. |
| `absorbedSurplusTokens` | Language | Additional tokens this language absorbed from the refill pool during Tier 1.5. |
| `absorbedSurplusDocuments` | Language | Additional complete documents this language absorbed from the refill pool. |
| `overshootTokens` | Language & Source | Number of tokens by which the soft budget was crossed by complete documents. |
