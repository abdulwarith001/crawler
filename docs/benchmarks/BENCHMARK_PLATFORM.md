# 🚀 Unified Benchmark Platform & Execution Engine Reference

This guide provides the complete operational manual for executing, configuring, and analyzing academic foundation benchmarks using the **Nylon V1 Benchmark Platform** ([`cli/benchmark/run.py`](file:///Users/engmare/personal-projects/crawler/cli/benchmark/run.py)).

---

## ⚙️ Configuration File: `config/yaml/benchmark/benchmark.yaml`

The benchmark platform is configured via [`config/yaml/benchmark/benchmark.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/benchmark/benchmark.yaml):

```yaml
checkpoint: checkpoints/v3_base/latest.pt              # Target PyTorch model checkpoint (.pt)
tokenizer: models/v3/tokenizer                         # Trained Tokenizer directory
eval_data_dir: data/shards/stage1                      # Evaluation sharded dataset directory
output_dir: evaluations/benchmark                      # Target report storage directory

suite: all                                             # 'all', 'language_modeling', 'knowledge', 'reasoning', 'code', 'context', 'contamination'
split: test                                            # 'validation' or 'test'
limit: null                                            # Optional problem cap (e.g. 50, null for full run)

device: auto                                           # 'auto', 'cuda', 'mps', 'cpu'
dtype: bfloat16                                        # 'bfloat16', 'float32', 'float16'
batch_size: 4                                          # Inference micro-batch size
seed: 42

mcq_scoring_policy: length_normalized                  # 'length_normalized' or 'raw_sum'
sandbox_timeout_seconds: 3.0                           # Execution timeout per coding problem
sandbox_max_memory_mb: 256                             # Process memory ceiling
reasoning_max_new_tokens: 256                          # Generation length cap for GSM8K CoT
reasoning_temperature: 0.0                             # Deterministic greedy generation
contamination_ngram_size: 13                           # Overlap shingle size
```

---

## 🏃 Execution Commands

### 1. Master Evaluation Runs
```bash
# Run all 6 evaluation suites on the test split:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml

# Run on validation split for rapid checkpoint iteration:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --split validation
```

### 2. Running Individual Capability Suites
```bash
# Suite 1: Language Modeling Loss & Perplexity across all 9 pretraining domains:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite language_modeling

# Suite 2: Academic Multiple-Choice Knowledge (MMLU, ARC, HellaSwag, OpenBookQA):
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite knowledge

# Suite 3: Mathematical Multi-Step Reasoning (GSM8K):
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite reasoning --limit 50

# Suite 4: Python Code Generation & Unit Testing (HumanEval, MBPP):
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite code

# Suite 5: Context Length Stability Ladder (128 -> 4096 tokens):
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite context

# Suite 6: Pretraining Contamination Audit:
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite contamination
```

---

## 🔬 In-Depth Suite Specifications

### Suite 1: Multi-Domain Language Modeling (`LanguageModelingHarness`)
* **Measures**: Cross-Entropy Loss, Perplexity ($\text{PPL} = \exp(\text{loss})$), and Inference Throughput ($\text{tokens/sec}$).
* **Coverage**: Evaluates sharded validation sets across all 9 pretraining domains (Python, Rust, TypeScript, Go, C++, Java, Books, StackOverflow, DevDocs).
* **Output**: `evaluations/benchmark/<run_id>/language_modeling/domain_breakdown.json`.

---

### Suite 2: Multiple-Choice Knowledge (`MCQEngine`)
* **Benchmarks**: MMLU (14 STEM/Humanities subjects), ARC-Challenge, HellaSwag, OpenBookQA.
* **Scoring Formula**: Length-normalized conditional log-likelihood ranking over choice tokens:
  $$\hat{c} = \arg\max_{c} \frac{1}{|c|} \sum_{t=1}^{|c|} \log P(c_t \mid \text{Prompt}, c_{<t})$$
* **Output**: Individual JSON score files per benchmark with confidence calibration scores.

---

### Suite 3: Mathematical Reasoning (`ReasoningEvaluator`)
* **Benchmark**: OpenAI GSM8K (1,319 problems).
* **Generation**: Deterministic greedy decoding (`temperature=0.0`) allowing step-by-step chain-of-thought derivations.
* **Verification**: Extracts numeric values following `#### <number>` or final sentence equations and validates against ground truth float/int values.

---

### Suite 4: Sandboxed Code Execution (`CodeEvaluator`)
* **Benchmarks**: OpenAI HumanEval (164 tasks) and Google MBPP (974 tasks).
* **Sandboxing Guarantees**:
  * Runs inside isolated subprocesses with restricted environment variables.
  * Hard CPU timeout enforcement: defaults to **3.0 seconds** per test.
  * Virtual memory limits: capped at **256 MB** per process via `resource.setrlimit`.
* **Metric**: Pass@1 functional correctness rate.

---

### Suite 5: Context Length Scaling Ladder (`ContextEvaluator`)
* **Ladder**: Tests perplexity and needle-in-haystack retrieval across sequence lengths: $128 \to 256 \to 512 \to 1024 \to 2048 \to 4096$.
* **Goal**: Verifies that Rotary Position Embeddings (RoPE) and Grouped-Query Attention (GQA) do not suffer sequence degradation at sequence boundaries.

---

### Suite 6: Contamination Auditor (`ContaminationAuditor`)
* **Method**: 13-gram rolling shingle hashing.
* **Goal**: Detects if evaluation test problems appear verbatim or near-verbatim in pretraining shards.

---

## 📋 Summary Reports & Artifacts

When a benchmark run completes, a unified markdown report and JSON metadata artifact are generated:

```bash
cat evaluations/benchmark/latest/summary_report.md
```

### Example Summary Output:
```text
================================================================================
                    🚀 NYLON V1 BENCHMARK EVALUATION REPORT
================================================================================
  Model Preset          : 1B (24 Layers, 2048 Dim, 4096 Context, 65536 Vocab)
  Checkpoint Evaluated  : checkpoints/v3_base/latest.pt
  Target Split          : TEST (Held-Out)
--------------------------------------------------------------------------------
  Language Modeling     : PPL = 14.82 (Global Cross-Entropy: 2.696)
  MMLU (14 Subjects)    : 34.20% (Zero-Shot Length-Normalized)
  ARC-Challenge         : 38.60% (Zero-Shot)
  HellaSwag             : 51.40% (Zero-Shot)
  OpenBookQA            : 42.00% (Zero-Shot)
  GSM8K (Math CoT)      : 22.40% (Exact Match)
  HumanEval (Pass@1)    : 18.29% (Sandboxed Execution)
  MBPP (Pass@1)         : 24.10% (Sandboxed Execution)
  Contamination Audit   : 0.00% Clean (Zero Test Overlap Detected)
================================================================================
```
