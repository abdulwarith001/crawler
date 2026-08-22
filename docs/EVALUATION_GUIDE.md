# 📊 Automated GPT Model Evaluation & Benchmarking Guide (v2)

This guide documents the automated evaluation harness, 9-domain prompt benchmarking suite, validation perplexity engine, diagnostic token logging, and side-by-side checkpoint comparison tools for the v2 336M GPT model.

---

## 🛠️ Quick Commands

### 1. Fast Validation Perplexity & Loss Evaluation
Measures exact Cross-Entropy loss and Perplexity on the unseen validation or test split (`data/v2/validation.bin`):
```bash
PYTHONPATH=. python3 cli/pretraining/evaluate_loss.py \
    --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
    --dataset data/v2/validation.bin \
    --context-length 2048 \
    --batch-size 4
```

---

### 2. Run Comprehensive 9-Domain Benchmark Suite
Evaluates generation quality across all 9 data domains (Python, TypeScript, Rust, Go, C++, Java, SQL, Competitive Programming, Stack Overflow, DevDocs, Books, Reddit):
```bash
PYTHONPATH=. python3 cli/pretraining/evaluate_model.py \
    --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
    --tokenizer models/v2/tokenizer \
    --prompts evaluation-config/v2_benchmarks.json \
    --output evaluations/v2 \
    --max-new-tokens 150 \
    --temperature 0.7 \
    --top-k 50 \
    --top-p 0.9 \
    --repetition-penalty 1.2
```

---

### 3. Run Deterministic Greedy Evaluation (`temperature=0`)
```bash
PYTHONPATH=. python3 cli/pretraining/evaluate_model.py \
    --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
    --tokenizer models/v2/tokenizer \
    --prompts evaluation-config/v2_benchmarks.json \
    --temperature 0
```

---

### 4. Compare Multiple Checkpoints Side-by-Side
```bash
PYTHONPATH=. python3 cli/pretraining/compare_evaluations.py \
    evaluations/v2/step_5000 \
    evaluations/v2/step_10000 \
    evaluations/v2/step_20000
```

---

## 📂 Output Directory Structure

Each checkpoint evaluation is saved under a self-contained, step-isolated directory corresponding to the checkpoint step number:

```
evaluations/
└── v2/
    ├── manifest.json                     # Registry of all completed evaluation runs
    ├── step_5000/
    │   ├── metadata.json                 # Model, checkpoint, tokenizer, & hardware metadata
    │   ├── statistics.json               # Overall & per-category aggregate metrics
    │   ├── prompts.json                  # Copy of prompt suite evaluated
    │   └── prompts/
    │       ├── py_001/
    │       │   ├── result.json           # Compact prompt result & decoding info
    │       │   └── tokens.json           # Detailed token diagnostics & top 10 candidates
    │       ├── ts_001/
    │       ├── rust_001/
    │       └── ...
    └── step_15000/
        ├── metadata.json
        ├── statistics.json
        ├── prompts.json
        └── prompts/
            └── ...
```

---

## 🔬 Benchmark Categories Covered (`evaluation-config/v2_benchmarks.json`)

| Category | Description | Target Capabilities |
| :--- | :--- | :--- |
| `python_code` | Python algorithms, async I/O, data structures | Type hints, docstrings, clean syntax |
| `typescript_code` | TypeScript interfaces, event emitters, backend services | Generic types, promises, strict typing |
| `rust_code` | Rust concurrency, threads, binary trees | Borrow checker syntax, `Arc<Mutex<T>>` |
| `go_code` | Go goroutines, channels, HTTP handlers | Idiomatic concurrency, error handling |
| `cpp_code` | C++ templates, thread-safe queues | Modern C++ pointers & memory |
| `java_code` | Java concurrent collections, LRU caches | Standard OOP & multithreading |
| `sql_code` | SQL Window functions, CTEs | Relational querying & aggregation |
| `competitive_programming` | Algorithmic problems (DP, substrings, constraints) | Algorithmic logic & complexity |
| `stackoverflow_debugging` | Error diagnostics (CUDA OOM, React loops, Go race conditions) | Real-world problem solving |
| `api_documentation` | REST API schemas, Kubernetes probes | Structured specification completion |
| `cs_theory_and_books` | CAP theorem, B+ trees, system design | Deep technical explanations |
| `technical_discussions` | Microservices vs Monoliths, WebSockets | Engineering trade-off analysis |
