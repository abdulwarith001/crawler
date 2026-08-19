# 🧹 Production-Grade Global Deduplication Engine (`dedup`)

The **Deduplication Engine** (`src/dedup/`) is Stage 2 of the pipeline. It consumes validated documents from `output/validated/`, executes a 5-stage deduplication pipeline across all sources simultaneously, and writes clean deduplicated records into `output/deduplicated/{source}.jsonl` and `output/deduplicated/deduplicated.jsonl`.

---

## 🗺️ Position in Pipeline

```text
output/transformed/ ──→ [validate] ──→ output/validated/
                                              ↓
                                      ⭐ [dedup] ⭐
                                              ↓
                                   output/deduplicated/
                                   ├── github.jsonl
                                   ├── stackoverflow.jsonl
                                   ├── books.jsonl
                                   └── deduplicated.jsonl
                                              ↓
                                      [select:corpus]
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

## 🛡️ Content Redundancy vs. Knowledge Complementarity

The deduplication engine is carefully calibrated to eliminate actual copy-pasted clones while **preserving valuable complementary knowledge across domains**:

* ❌ **Purged (Redundancy):** Identical code files copied across multiple GitHub repositories, duplicate Stack Overflow answers copied verbatim, repetitive license boilerplates.
* ✅ **Preserved (Complementarity):** 
  * `DevDocs`: API specification for `Array.prototype.map()`
  * `Documentation`: Tutorial on how to use `Array.map()`
  * `GitHub`: Real-world software implementation using `Array.map()`
  * `Stack Overflow`: Troubleshooting why `Array.map()` returns undefined.

---

## ⚡ Multi-Stage Deduplication Strategy Hierarchy

1. **Stage 1: `ExactHashStrategy`**: Instant $O(1)$ SHA-256 hash detection for identical text.
2. **Stage 2: `NormalizedHashStrategy`**: Lowercases, collapses whitespace, and strips non-alphanumeric punctuation before SHA-256 hashing.
3. **Stage 3: `SimHashStrategy`**: Computes 64-bit SimHash feature fingerprints over word shingles with 4-block 16-bit Multi-Index partitioning for $O(1)$ candidate lookups.
4. **Stage 4: `MinHashLshStrategy`**: Generates $K=64$ MinHash permutation signatures, partitioned into $b=16$ LSH band buckets ($r=4$ rows/band) to detect near-duplicates ($>85\%$ Jaccard similarity) in $O(N)$ time.
5. **Stage 5: `CodeSimilarityStrategy`**: Source-agnostic code structural clone detection with microsecond `charCodeAt` sampling.

---

## 💻 Command Usage

```bash
# Run global multi-stage deduplication:
npm run dedup
```

---

## 📁 Output Directory Structure (`output/deduplicated/`)

```text
output/deduplicated/
├── github.jsonl
├── stackoverflow.jsonl
├── books.jsonl
├── reddit.jsonl
├── devdocs.jsonl
├── wikipedia_dump.jsonl
├── cp.jsonl
├── commoncrawl.jsonl
├── documentation.jsonl
├── deduplicated.jsonl         # Unified deduplicated stream
└── duplicates_removed.json   # Full audit report with per-source metrics
```
