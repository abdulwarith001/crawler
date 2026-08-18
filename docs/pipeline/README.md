# 🕷️ 7-Stage Data Pipeline Documentation

This directory contains detailed technical documentation for each stage of the automated multi-source dataset preparation pipeline.

---

## 🗺️ Pipeline Architecture & Stages

```
┌─────────────┐     ┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│ Stage 1     │ ──> │ Stage 2     │ ──> │ Stage 3      │ ──> │ Stage 4      │
│ Collectors  │     │ Extractors  │     │ Transformers │     │ Validator    │
└─────────────┘     └─────────────┘     └──────────────┘     └──────────────┘
                                                                     │
┌─────────────┐     ┌─────────────┐     ┌──────────────┐             │
│ Stage 7     │ <── │ Stage 6     │ <── │ Stage 5      │ <───────────┘
│ Splitter    │     │ Corpus      │     │ Deduplication│
└─────────────┘     └─────────────┘     └──────────────┘
```

---

## 📚 Stage Documentation Index

| Stage | Document | Purpose & Responsibilities |
|:------|:---------|:---------------------------|
| **Stage 1** | [COLLECTORS.md](COLLECTORS.md) | Multi-plugin raw data harvesting (GitHub, DevDocs, Docs, Stack Overflow, Wikipedia, Books, Reddit, Common Crawl). |
| **Stage 2** | [EXTRACTORS.md](EXTRACTORS.md) | Worker pools & HTML/Markdown structure extraction to `.jsonl`. |
| **Stage 3** | [TRANSFORMERS.md](TRANSFORMERS.md) | Text formatting, section filtering, LLM instruction document assembly. |
| **Stage 4** | [VALIDATOR.md](VALIDATOR.md) | Quality gates, universal schema rules, UTF-8 checks, rejection logging. |
| **Stage 5** | [DEDUPLICATION_ENGINE.md](DEDUPLICATION_ENGINE.md) | MinHash & SimHash near-duplicate document removal across sources. |
| **Stage 6** | [CORPUS_BUILDER.md](CORPUS_BUILDER.md) | Merging deduplicated data into official immutable release bundle (`corpus.jsonl`). |
| **Stage 7** | [DATASET_SPLITTER.md](DATASET_SPLITTER.md) | Deterministic train / val / test splitting (`train.jsonl`, `val.jsonl`, `test.jsonl`). |
| **Stage 8** | [BACKUP.md](BACKUP.md) & [PARQUET_EXPORT.md](PARQUET_EXPORT.md) | Multipart Hugging Face backup, secret filtering, checkpoint restore & ZSTD Parquet release. |

---

## ⚡ Execution Shortcut

Run the entire pipeline from end to end:

```bash
NODE_OPTIONS="--max-old-space-size=40960" npm run pipeline
```

Or skip raw data collection if files are already downloaded:

```bash
NODE_OPTIONS="--max-old-space-size=40960" npm run pipeline -- --skip-collect
```
