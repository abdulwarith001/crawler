# End-to-End System Architecture: Web Crawler to GPT DataLoader

This document provides a comprehensive technical breakdown of the entire AI Data Processing Infrastructure, tracing the journey of data from raw web pages to high-throughput mini-batches ready for PyTorch GPT model training.

---

## 🏛️ Overall Pipeline Architecture

```
                                  STAGE 1: CRAWLING & EXTRACTION
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│   Web Pages / URLs     │ ───► │ HTML Extractor Engine  │ ───► │ Cleaned JSON Documents │
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
                                                                            │
                                                                            ▼
                                                                  STAGE 2: CORPUS BUILDING
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│ Plain Text Corpus      │ ◄─── │ Document Delimitation  │ ◄─── │ Deduplication Engine   │
│ (dev-to.corpus.txt)    │      └────────────────────────┘      └────────────────────────┘
└────────────────────────┘
            │
            ▼
    STAGE 3: TOKENIZATION (BPE)
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│ BPE Tokenizer Trainer  │ ───► │ Vocabulary (32,000)    │ ───► │ Tokenizer Model Files  │
└────────────────────────┘      └────────────────────────┘      │ (models/tokenizer/)    │
                                                                └────────────────────────┘
                                                                            │
                                                                            ▼
                                                                  STAGE 4: STREAMING ENCODER
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│ Memory-Mapped Binary   │ ◄─── │ Seeded PRNG Splitter   │ ◄─── │ Streaming Line Encoder │
│ (data/train.bin uint16)│      │ (95% Train / 5% Val)   │      │ (append <eos>, O(1)RAM)│
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
            │
            ▼
    STAGE 5: DATASET BUILDER
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│ np.memmap Dataset      │ ───► │ Context Window Slicer  │ ───► │ Shifted Target Generator│
│ (zero-copy memory)     │      │ (L = 512, S = 512)     │      │ (x = t_0..L-1, y = t_1..L)│
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
                                                                            │
                                                                            ▼
                                                                  STAGE 6: PYTORCH DATALOADER
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│ PyTorch GPTDataLoader  │ ───► │ BatchCollator          │ ───► │ DevicePrefetcher       │
│ (Multi-worker, seed 42)│      │ (Stack 2D torch.long)  │      │ (Async MPS/CUDA VRAM)  │
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
                                                                            │
                                                                            ▼
                                                                ┌────────────────────────┐
                                                                │ Custom GPT Model       │
                                                                └────────────────────────┘
```

---

## 🔍 Detailed Component Deep Dive

### Stage 1: Web Crawler & Data Extraction (`src/`)
* **Technology**: Node.js / TypeScript
* **Function**: Crawls technical web articles (e.g. dev.to) concurrently with rate limiting, robots.txt parsing, and visited URL deduplication.
* **Extractor Engine**: Strips HTML tags, extracts title, body, author, tags, and reading time into clean JSON objects (`output/articles.jsonl`).

### Stage 2: Corpus Builder (`src/corpus/corpusBuilder.ts`)
* **Technology**: TypeScript
* **Function**: Takes structured JSON documents and formats them into a single plain text corpus file (`output/dev-to.corpus.txt`).
* **Format**: Delimits document fields with structural tags and appends newline boundaries:
  ```text
  Title: Posts Tags: devchallenge frontendchallenge css javascript ...
  ```

### Stage 3: Custom Byte Pair Encoding (BPE) Tokenizer (`llm/tokenizer/`)
* **Technology**: Python 3.12+ (Built from scratch without external dependencies like tiktoken or HuggingFace Tokenizers)
* **Function**: Trains a 32,000-subword vocabulary directly on `dev-to.corpus.txt`.
* **Key Components**:
  1. **Normalizer**: Unicode NFKC normalization and whitespace standardization.
  2. **PreTokenizer**: Splits text on whitespace, punctuation, and code symbols into byte frequency dictionaries.
  3. **BPE Trainer**: Iteratively merges the most frequent adjacent byte pairs until reaching the 32,000 vocabulary size limit.
  4. **Serializer**: Saves trained artifacts into `models/tokenizer/` (`tokenizer.json`, `vocab.json`, `merges.txt`, `metadata.json`).

### Stage 4: Streaming Corpus Encoder (`llm/encoder/`, `encode_corpus.py`)
* **Technology**: Python 3.12+, NumPy
* **Function**: Converts raw text into binary integer token files ready for LLM training.
* **Guarantees**:
  - **$\mathcal{O}(1)$ RAM Footprint**: Generator-based streaming line reader (`CorpusReader`) reads text line by line, ensuring memory usage stays flat (~65 MB) regardless of corpus size.
  - **Automatic `uint16` Optimization**: Because vocabulary size is 32,000 ($< 65,536$), token IDs are packed as 2-byte `uint16` integers, cutting disk storage and memory by 50% compared to standard 32-bit integers.
  - **Seeded PRNG Dataset Splitter**: Uses `random.Random(seed=42)` to assign documents to 95% training (`data/train.bin`) and 5% validation (`data/validation.bin`) with 100% byte-for-byte reproducibility.
  - **Boundary Injection**: Automatically appends `<eos>` token ID (`3`) to the end of every document.

### Stage 5: Zero-Copy GPT Dataset Builder (`llm/dataset/`, `inspect_dataset.py`)
* **Technology**: Python 3.12+, NumPy `np.memmap`, PyTorch
* **Function**: Transforms binary token files into training sample sequence pairs for auto-regressive Next-Token Prediction.
* **Key Concepts**:
  - **Memory Mapping (`np.memmap`)**: Virtual memory mapping allows opening 300+ MB or 500+ GB binary datasets instantly with zero memory allocation.
  - **Auto-Regressive Shifted Targets**: For a context length $L = 512$:
    - Input sequence: $x = [t_0, t_1, t_2, \dots, t_{L-1}]$
    - Target sequence: $y = [t_1, t_2, t_3, \dots, t_L]$ ($y$ is $x$ shifted right by 1 token).

### Stage 6: High-Throughput PyTorch GPT DataLoader Engine (`llm/dataloader/`, `inspect_dataloader.py`)
* **Technology**: Python 3.12+, PyTorch 2.x
* **Function**: Asynchronously fetches, collates, and prefetches mini-batches directly into GPU/MPS VRAM for model execution.
* **Key Components**:
  1. **`TrainingConfig`**: Central configuration object managing batch sizes, context lengths, hardware targets, worker process counts, and random seeds.
  2. **`Batch`**: Container object holding $x$ and $y$ tensors with `.to("mps")` or `.to("cuda")` device transfer methods.
  3. **`BatchCollator`**: Stacks $B$ individual 1D samples into 2D mini-batch tensors of shape $(B, L)$ and enforces `torch.long` (`int64`) data type.
  4. **`GPTSampler`**: Deterministic random index generator using `torch.Generator().manual_seed(seed + epoch)` for reproducible multi-epoch shuffling.
  5. **`DevicePrefetcher`**: Asynchronously non-blockingly prefetches mini-batches to GPU/MPS memory (`mps:0` / `cuda:0`) to overlap CPU loading with GPU model execution.

---

## 📊 Summary Data Flow & Format Transformations

| Stage | Input Format | Processing Engine | Output Format | Output Size / Performance |
|---|---|---|---|---|
| **1. Crawl** | Web HTML Pages | Node.js Extractor | `output/articles.jsonl` | Raw text JSON records |
| **2. Build Corpus** | `articles.jsonl` | `corpusBuilder.ts` | `output/dev-to.corpus.txt` | 457.24 MB text file |
| **3. Tokenize** | `dev-to.corpus.txt` | `train_tokenizer.py` | `models/tokenizer/` | 32,000 subword vocabulary |
| **4. Encode** | `dev-to.corpus.txt` | `encode_corpus.py` | `data/train.bin` (uint16) | 340.31 MB (178.4M tokens @ 360k tok/s) |
| **5. Build Dataset**| `data/train.bin` | `GPTDataset` (`np.memmap`)| $(x, y)$ shifted sequence pairs | 331,040 samples ($L=512$, $\mathcal{O}(1)$ RAM) |
| **6. DataLoader** | `GPTDataset` | `inspect_dataloader.py` | `Batch(x: (32,512), y: (32,512))` | 3.12M tokens/sec on Apple MPS GPU |
