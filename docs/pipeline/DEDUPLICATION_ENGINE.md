# 🧹 Production-Grade Deduplication Engine

The **Deduplication Engine** (`src/dedup/`) consumes validated documents from `output/validated/`, executing a 5-stage deduplication pipeline to detect exact and near-duplicates while using `QualityScorer` to select the best document in every cluster.

```
Collectors ➔ Extractors ➔ Transformers ➔ Validators ➔ [ DEDUPLICATION ENGINE ] ➔ Corpus Builder ➔ Dataset Splitter ➔ Tokenizer ➔ Training
```

---

## 🏗️ Architecture

```text
src/dedup/
├── types/                              # Deduplication Schema, Strategy Contracts & Metrics
│   └── index.ts
├── config/                             # Options, Thresholds & Default Config Loader
│   ├── dedupConfig.ts
│   └── dedupConfigLoader.ts
├── strategies/                         # Multi-Stage Strategy Subsystem (Stage 1..5)
│   ├── dedupStrategyInterface.ts       # DedupStrategy interface contract
│   ├── strategyRegistry.ts             # Dynamic Strategy Registry
│   ├── exactHashStrategy.ts            # Stage 1: Exact SHA-256 Hash
│   ├── normalizedHashStrategy.ts       # Stage 2: Whitespace & Case Normalized Hash
│   ├── simHashStrategy.ts              # Stage 3: 64-bit Feature SimHash + 4-block Multi-Index
│   ├── minHashLshStrategy.ts           # Stage 4: MinHash (K=64) + Locality Sensitive Hashing (LSH)
│   └── codeSimilarityStrategy.ts       # Stage 5: Structural Token & AST Code Clone Similarity
├── storage/                            # Stream Reader & JSONL Writer Subsystem
│   ├── dedupReader.ts                  # Streams output/validated/*.jsonl
│   └── dedupWriter.ts                  # Writes output/deduplicated/deduplicated.jsonl & duplicates_removed.json
├── engine/                             # Core Processing Engine & Pipeline
│   ├── qualityScorer.ts                # Source-agnostic Quality Scorer
│   ├── dedupEngine.ts                  # Strategy execution & quality score comparison
│   └── dedupPipeline.ts                # Processing sequence orchestrator
├── workers/                            # Multi-Core CPU Worker Pool
│   ├── signatureWorker.ts              # Concurrent signature calculation
│   └── dedupWorkerPool.ts              # Worker thread pool manager
├── dedupOrchestrator.ts                # Master Deduplication Orchestrator & CLI Facade
└── index.ts                            # Export Index File
```

---

## ⚡ Multi-Stage Deduplication Pipeline

1. **Stage 1: `ExactHashStrategy`**: Instant $O(1)$ SHA-256 hash detection for identical text.
2. **Stage 2: `NormalizedHashStrategy`**: Lowercases, collapses whitespace, and strips non-alphanumeric punctuation before SHA-256 hashing.
3. **Stage 3: `SimHashStrategy`**: Computes 64-bit SimHash feature fingerprints over word shingles with 4-block 16-bit Multi-Index partitioning for $O(1)$ candidate lookups.
4. **Stage 4: `MinHashLshStrategy`**: Generates $K=64$ MinHash permutation signatures, partitioned into $b=16$ LSH band buckets ($r=4$ rows/band) to detect near-duplicates ($>80\%$ Jaccard similarity) in $O(N)$ time.
5. **Stage 5: `CodeSimilarityStrategy`**: Source-agnostic code structural clone detection with microsecond `charCodeAt` sampling.

---

## 💻 Command Usage

```bash
# Run multi-stage deduplication over output/validated datasets:
npm run dedup

# Custom input/output paths:
npm run dedup -- output/validated output/deduplicated/deduplicated.jsonl output/deduplicated/duplicates_removed.json
```
