# 🔬 Academic Benchmarking & Foundation Evaluation Platform (Nylon V1)

Welcome to the **Nylon V1 Benchmark & Evaluation Documentation**. This platform provides automated, reproducible, multi-suite academic benchmarking for base foundation models prior to downstream SFT and RL alignment.

---

## 🗺️ Documentation Architecture

| Guide | File | Focus Area |
|:------|:-----|:-----------|
| **[Benchmark Data Platform](BENCHMARK_DATA.md)** | `docs/benchmarks/BENCHMARK_DATA.md` | Dataset acquisition, schemas, splits, and offline caching for HumanEval, MBPP, GSM8K, MMLU, ARC, HellaSwag, and OpenBookQA. |
| **[Benchmark Platform & Runner](BENCHMARK_PLATFORM.md)** | `docs/benchmarks/BENCHMARK_PLATFORM.md` | Complete execution manual for `cli.benchmark.run`, 6 evaluation suites, sandboxed code execution, CoT math extraction, and reporting. |

---

## ⚡ Quick Start

### 1. Fetch Official Benchmark Datasets
Download and cache all official evaluation datasets locally:
```bash
python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml --all
```

### 2. Run Comprehensive Full Benchmark Pass
Runs all 6 evaluation suites across all 8 capability pillars:
```bash
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml
```

### 3. Run Targeted Suite Evaluations
Evaluate only a specific capability pillar or run a quick smoke-test:
```bash
# Language modeling loss & perplexity only:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite language_modeling

# Mathematical reasoning (GSM8K) only:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite reasoning --limit 50

# Sandboxed Python code execution (HumanEval, MBPP) only:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite code

# Fast smoke-test (capped at 10 examples per benchmark):
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --limit 10
```

---

## 📊 The 6 Core Evaluation Suites

```
                                  ┌── 1. Language Modeling (Perplexity & Cross-Entropy)
                                  ├── 2. Academic MCQ (MMLU, ARC, HellaSwag, OpenBookQA)
                                  ├── 3. Math Reasoning (GSM8K Numeric Answer Verification)
  cli.benchmark.run (Nylon V1) ───┼── 4. Sandboxed Code Execution (HumanEval & MBPP Pass@1)
                                  ├── 5. Context Ladder Scaling (128 -> 4,096 tokens)
                                  └── 6. Contamination Audit (13-gram Pretraining Overlap)
```

1. **Language Modeling Harness**: Evaluates exact cross-entropy loss, perplexity (PPL), and generation throughput across all 9 pretraining domains.
2. **Multiple-Choice Knowledge Engine**: Zero-shot length-normalized log-likelihood ranking over candidate tokens for MMLU (14 subjects), ARC-Challenge, HellaSwag, and OpenBookQA.
3. **Mathematical Reasoning Engine**: Generates multi-step Chain-of-Thought (CoT) solutions and applies strict numeric extraction against OpenAI GSM8K ground truth.
4. **Sandboxed Code Execution**: Executes model-generated Python solutions in isolated subprocesses with CPU timeouts (3.0s) and virtual memory ceilings (256MB) to measure Pass@1.
5. **Context Scaling Ladder**: Validates long-context stability across sequence lengths ($128 \to 256 \to 512 \to 1024 \to 2048 \to 4096$).
6. **Contamination Audit Engine**: Scans model-generated text against pretraining shingle databases using 13-gram overlap detection to catch memorization.

---

## 📁 Output Directory & Report Artifacts

All evaluation runs generate isolated, versioned reporting directories under `evaluations/benchmark/`:

```text
evaluations/benchmark/
└── run_20260913_120000/
    ├── manifest.json                     # Environment, git commit, and model fingerprint
    ├── summary_report.md                 # Formatted markdown executive summary
    ├── summary_report.json               # Machine-readable composite score payload
    ├── language_modeling/
    │   └── domain_breakdown.json         # Per-domain loss, perplexity, and token counts
    ├── knowledge/
    │   ├── mmlu.json                     # Per-subject MMLU scores & calibration
    │   ├── arc.json                      # ARC-Challenge accuracy
    │   ├── hellaswag.json                # HellaSwag completion accuracy
    │   └── openbookqa.json               # OpenBookQA accuracy
    ├── reasoning/
    │   └── gsm8k.json                    # Exact-match accuracy & step failures
    ├── code/
    │   ├── humaneval.json                # Pass@1 execution statistics & error traces
    │   └── mbpp.json                     # MBPP unit test passes
    └── contamination/
        └── audit_results.json            # N-gram overlap percentages
```
