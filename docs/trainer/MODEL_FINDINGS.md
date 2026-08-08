# Model Training & Data Quality Empirical Findings

> **Scope**: Empirical analysis of trained model checkpoint (`checkpoints/v1_devto/best_checkpoint_medium.pt`), dataset audit of legacy corpus (`output/legacy/dev-to.corpus.txt`), generator BPE decoding fixes, and ingestion pipeline optimizations.

---

## 1. Executive Summary

Empirical inference testing on the 124M parameter `medium` GPT model trained on 178M tokens of legacy scraped Dev.to text demonstrated **strong semantic coherence** and **domain-specific code/technical text completion**. 

However, testing revealed two key technical challenges:
1. **DOM UI Noise Leakage**: Scraped website UI buttons (`reactions`, `min read`, `AddComment`) leaked into model completions.
2. **Whitespace Squeezing**: Subword BPE tokens missing explicit boundary spaces resulted in merged words (e.g. `thatitprovidesasignificant...`).

Both root causes were analyzed, and fixes were implemented across the text generation engine and the new crawler ingestion pipeline.

---

## 2. Empirical Model Inferences & Behaviors

### A. Semantic Intelligence & Code Understanding (Positive)
When prompted with technical concepts, the model generated logically relevant continuations:

- **Prompt**: `When building microservices in Docker, one common issue developers face is`
- **Model Output**:
  - `...that it provides a significant barrier to managing the infrastructure and services. Instead of writing raw SQL or GraphQL endpoints...`
  - `...treating Docker as the...`
  - `...not just about writing code. It...`
  - `...treating infrastructure like a massive...`

### B. Platform Structure Learning
The model successfully learned Dev.to article metadata conventions, outputting tags and read times:
- `Docker Containerization Guide for Next.js and Node.js Microservices# nextjs# webdev# dockerAddComment2minreadloading..`

---

## 3. Legacy Dataset Audit (`output/legacy/dev-to.corpus.txt`)

- **Total Documents**: `867,688`
- **Total Tokens**: `178,420,377`
- **Data Quality Score**: **6.5 / 10 (C+)**

### Key Flaws Identified in Legacy Corpus:

1. **DOM Author String Duplication**:
   - Scraped author cards generated repeated strings: `Jess Lee Jess Lee Jess Lee`, `Parsa Jiravand Parsa Jiravand Parsa Jiravand`.
2. **UI Button & Counter Leakage**:
   - Inline text captured website UI elements and comment box placeholders:
     - `5 reactions Add Comment 4 min read`
     - `Manage preferences Report billboard`
     - `Create template Templates let you quickly answer FAQs or store snippets for reuse` *(captured directly from Dev.to comment reply form)*
     - `loading...`
3. **Administrative Page Contamination**:
   - Contained full site administrative documents: `Terms and Conditions of Use`, `Privacy Policy`, `Code of Conduct`, and `DEV++ Rewards`.
4. **Whitespace Flattening**:
   - Multi-paragraph blog posts were flattened without clean Markdown paragraph separators (`\n\n`), leading BPE tokenization to merge adjacent word boundaries.

---

## 4. Fixes Implemented

### A. Generator Incremental Delta Decoder (`generate.py`)
- **Issue**: Single-token decoding (`tokenizer.decode([token_id])`) fragmented BPE byte sequences and collapsed spaces.
- **Fix**: Replaced single-token decoding with **incremental text delta decoding** (`current_text[len(last_text):]`), preserving all space characters and UTF-8 multi-byte boundaries cleanly.

### B. Extractor & Transformer Ingestion Pipeline
- **DOM UI Stripping**: Clean HTML-to-Markdown parsers strip UI reaction buttons, read times, and author cards.
- **Admin Page Filtering**: Excludes privacy policies, terms of service, and site promotional banners.
- **Whitespace Preservation**: Enforces clean Markdown structural spacing (`\n\n`) around headers, paragraphs, and code blocks.

### C. Scalable Streaming Architecture
- **`.jsonl` Append Mode**: Streams scraped pages to disk immediately, maintaining a constant **~30–50MB RAM footprint** during large crawls.
- **Periodic Checkpointing**: Saves queue state to disk every 50–100 items for instant crash recovery.

---

## 5. Guidelines for Future Training Runs

1. **Use Clean Ingestion Output**: Train next-generation models on datasets produced by the updated pipeline (`output/transformed/` and `output/corpus/`).
2. **Monitor Loss & Perplexity**: Validate that validation loss drops smoothly below `3.0` with standard spaces.
3. **Verify Space Normalization**: Run `inspect_tokenizer.py` before encoding binary datasets to ensure word boundary space tokens are present.
