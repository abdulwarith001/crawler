# 🔬 Base Foundation Model Evaluation & Benchmarking Platform

Production-grade, reproducible, leakage-aware evaluation infrastructure for autoregressive GPT base foundation models before instruction tuning (SFT).

---

## 🚀 Quickstart

Run a full evaluation using default settings in `config/yaml/eval.yaml`:

```bash
python -m cli.eval.run --config config/yaml/eval.yaml
```

Or pass CLI flags directly:

```bash
# 1. Full Battery across all 8 pillars (MMLU, GSM8K, HumanEval, ARC, HellaSwag, 9-Domain PPL, etc.)
python -m cli.eval.run \
  --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
  --tokenizer models/v2/tokenizer \
  --suite all \
  --split validation \
  --dtype bfloat16

# 2. Fast Development Smoke Test (Capped at 20 items)
python -m cli.eval.run \
  --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
  --suite all \
  --limit 20
```

---

## 🏛️ The 8 Evaluation Pillars

| Pillar | Subsystem | Methodology / Metric |
|---|---|---|
| **1. Multi-Domain LM** | 9 Domains + Global Aggregate | Token-weighted Cross-Entropy Loss & Perplexity on zero-copy memory-mapped `.bin` splits. |
| **2. Academic Knowledge** | **MMLU, ARC, HellaSwag, OpenBookQA** | Conditional Log-Likelihood: $\arg\max_c \sum \log P(c \mid \text{context})$. |
| **3. Mathematical Reasoning** | **GSM8K & Logic Probes** | Deterministic numeric extraction (`#### 42`, `\boxed{42}`) & exact accuracy. |
| **4. Sandboxed Code** | **HumanEval & MBPP** | Subprocess-isolated execution with CPU timeout (`3.0s`) and virtual memory cap (`256MB`) $\to$ Pass@1. |
| **5. Context Scaling** | **$\{128, 256, 512, 1024, 1536, 2048\}$** | Loss & perplexity degradation curves across sequence lengths. |
| **6. Calibration** | **ECE & Reliability Diagrams** | 10-bin confidence vs. accuracy calibration error. |
| **7. Contamination Audit** | **Pretraining Corpus Audit** | 13-gram shingle overlap against training splits. |
| **8. Generation Diagnostics** | **Token Diagnostics** | Token entropy, repetition rate, vocabulary diversity, and top-$k$ distribution. |

---

## ⚙️ Configuration Schema (`config/yaml/eval.yaml`)

```yaml
# Model & Tokenizer Paths
checkpoint: checkpoints/v2/checkpoint_medium_step_15000.pt
tokenizer: models/v2/tokenizer
eval_data_dir: data/v2_eval
output_dir: evaluations/base

# Scope & Split
suite: all                 # 'all' | 'language_modeling' | 'knowledge' | 'reasoning' | 'code' | 'context' | 'contamination'
split: validation          # 'validation' | 'test' (Locked scientific asset)
limit: null                # Optional int to cap batches/examples (e.g. 20 for smoke tests)

# Hardware & Precision
device: auto               # 'auto' | 'cuda' | 'mps' | 'cpu'
dtype: bfloat16            # 'bfloat16' | 'float32' | 'float16'
batch_size: 4
seed: 42

# Subsystem Parameters
mcq_scoring_policy: length_normalized  # 'length_normalized' | 'raw_sum'
sandbox_timeout_seconds: 3.0           # CPU execution timeout per code test
sandbox_max_memory_mb: 256             # Virtual memory cap per code execution
reasoning_max_new_tokens: 256          # Max tokens generated for math reasoning
reasoning_temperature: 0.0             # Greedy deterministic decoding
contamination_ngram_size: 13           # N-gram shingle length for overlap scanning
```

---

## 📁 Immutable Run Directory Layout

Every evaluation run creates an isolated, timestamped directory:

```
evaluations/base/<model_name>/<checkpoint_tag>/<run_id>/
├── eval_manifest.json            # Cryptographic SHA-256 reproducibility manifest
├── summary.json                  # Machine-readable consolidated metrics
├── summary.md                    # Human-readable executive markdown report
├── language_modeling/
│   └── domain_breakdown.json     # Per-domain loss, perplexity, and token stats
├── benchmarks/
│   ├── mmlu.json                 # 57 subjects + STEM/Humanities category breakdown
│   ├── arc.json                  # ARC-Easy & ARC-Challenge scores
│   ├── hellaswag.json            # Commonsense reasoning score
│   └── openbookqa.json           # Science fact QA score
├── reasoning/
│   └── gsm8k.json                # Exact accuracy and parse rates
├── code/
│   └── humaneval.json            # Sandboxed Pass@1, syntax rates, timeouts
├── context_length/
│   └── context_scaling.json      # Perplexity across sequence length ladder
├── calibration/
│   └── calibration_metrics.json  # ECE, MCE, and binned confidence data
└── contamination/
    └── contamination_audit.json  # 13-gram pretraining overlap statistics
```

---

## 🔒 Scientific Invariants & Test-Set Protection

1. **Pre-SFT Methodology:** Evaluates base models via conditional next-token probabilities rather than conversational chat prompting.
2. **Fail-Loud Protection:** Requesting `--split test` on a missing test asset raises `MissingTestSetError` loudly. **Zero silent fallback to validation is permitted.**
3. **Reproducibility:** Records exact SHA-256 hashes of weights, tokenizer, config, and git commit SHA.
