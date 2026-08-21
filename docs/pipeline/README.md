# 🕷️ Complete Pretraining Data Pipeline Documentation

This directory contains technical architecture documentation for each stage of the multi-source pretraining dataset preparation pipeline.

---

## 🗺️ Complete End-to-End Pipeline Architecture

```text
┌──────────────┐     ┌──────────────┐     ┌───────────────┐
│ 1. Harvest   │ ──> │ 2. Extract   │ ──> │ 3. Transform  │
│ (Collectors) │     │ (Extractors) │     │ (Transformers)│
└──────────────┘     └──────────────┘     └───────────────┘
                                                  │
┌──────────────┐     ┌──────────────┐             │
│ 5. Dedup     │ <── │ 4. Validate  │ <───────────┘
│ (Global Dedup│     │ (Schema & QA)│
└──────────────┘     └──────────────┘
       │
       ↓
┌──────────────┐     ┌──────────────┐     ┌───────────────┐     ┌──────────────┐
│ 6. Select    │ ──> │ 7. Split     │ ──> │ 8. Assemble   │ ──> │ 9. Export    │
│ (Soft Budget)│     │ (Stratified) │     │ (Final Corpus)│     │ (Parquet & HF│
└──────────────┘     └──────────────┘     └───────────────┘     └──────────────┘
```

---

## 📚 Documentation Index

| Step | Stage Module | CLI Command | Output Path | Document Link |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Collectors** | `npm run collect:<plugin>` | `output/raw/{source}/` | [COLLECTORS.md](COLLECTORS.md) |
| **2** | **Extractors** | `npm run extract:<plugin>` | `output/extracted/{source}/` | [EXTRACTORS.md](EXTRACTORS.md) |
| **3** | **Transformers** | `npm run transform:<plugin>` | `output/transformed/{source}/` | [TRANSFORMERS.md](TRANSFORMERS.md) |
| **4** | **Validator** | `npm run validate` | `output/validated/{source}.jsonl` | [VALIDATOR.md](VALIDATOR.md) |
| **5** | **Global Dedup** | `npm run dedup` | `output/deduplicated/{source}.jsonl` | [DEDUPLICATION_ENGINE.md](DEDUPLICATION_ENGINE.md) |
| **6** | **Source Selector** | `npm run select:corpus` | `output/selected/{source}.jsonl` | [SELECTION.md](SELECTION.md) |
| **7** | **Tokenizer Preparer** | `npm run prepare:tokenizer` | `output/tokenizer/train.{txt,jsonl}` | [TOKENIZER_PREPARATION.md](TOKENIZER_PREPARATION.md) |
| **8** | **Stratified Splitter** | `npm run split:dataset` | `output/split/{train,val,test}/` | [DATASET_SPLITTER.md](DATASET_SPLITTER.md) |
| **9** | **Corpus Assembler** | `npm run build:corpus` | `output/final/{train,val,test}.{jsonl,txt}` | [CORPUS_BUILDER.md](CORPUS_BUILDER.md) |
| **10**| **Parquet & Backup** | `python3 backup/export_parquet.py` | Hugging Face Dataset Repo | [PARQUET_EXPORT.md](PARQUET_EXPORT.md) & [BACKUP.md](BACKUP.md) |
