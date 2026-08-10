# Automated GPT Model Evaluation & Benchmarking Guide

This guide documents the automated evaluation harness, prompt benchmarking suite, diagnostic token logging, and side-by-side checkpoint comparison tools for our custom GPT model.

---

## 🛠️ Quick Commands

### 1. Run Checkpoint Evaluation
```bash
PYTHONPATH=. python3 evaluate_model.py \
    --checkpoint checkpoints/v1/checkpoint_medium_step_11000.pt \
    --tokenizer models/v1/tokenizer \
    --prompts evaluation-config/prompts.json \
    --output evaluations/v1 \
    --max-new-tokens 100 \
    --temperature 0.7 \
    --top-k 50 \
    --top-p 0.9 \
    --repetition-penalty 1.2
```

### 2. Run Deterministic Greedy Evaluation (`temperature=0`)
```bash
PYTHONPATH=. python3 evaluate_model.py \
    --checkpoint checkpoints/v1/checkpoint_medium_step_11000.pt \
    --tokenizer models/v1/tokenizer \
    --temperature 0
```

### 3. Compare Multiple Checkpoints Side-by-Side
```bash
PYTHONPATH=. python3 compare_evaluations.py \
    evaluations/v1/step_4000 \
    evaluations/v1/step_7000 \
    evaluations/v1/step_11000
```

### 4. Run Evaluation Harness Unit Tests
```bash
PYTHONPATH=. .venv/bin/pytest tests/test_evaluation_system.py -v
```

---

## 📂 Output Directory Structure

Each checkpoint evaluation is saved under a self-contained, step-isolated directory corresponding to the checkpoint step number:

```
evaluations/
└── v1/
    ├── manifest.json                     # Registry of all completed evaluation runs
    ├── step_4000/
    │   ├── metadata.json                 # Model, checkpoint, tokenizer, & software metadata
    │   ├── statistics.json               # Overall & per-category aggregate metrics
    │   ├── prompts.json                  # Copy of prompt suite evaluated
    │   └── prompts/
    │       ├── completion_001/
    │       │   ├── result.json           # Compact prompt result & decoding info
    │       │   └── tokens.json           # Detailed token diagnostics & top 10 candidates
    │       ├── technical_001/
    │       └── ...
    └── step_11000/
        ├── metadata.json
        ├── statistics.json
        ├── prompts.json
        └── prompts/
            └── ...
```

---

## 📄 Artifact Schemas

### 1. `metadata.json`
Captures model architecture, checkpoint metadata, tokenizer details, evaluation parameters, and system environment:
- **checkpoint**: Path, step, step source, file size bytes, SHA-256, best loss, train loss, val loss, epoch, learning rate.
- **model**: Preset, vocab size, context length, parameter count, embedding dim, layers, heads, MLP dim.
- **tokenizer**: Path, vocab size, metadata, SHA-256.
- **evaluation**: Prompt count, max new tokens, temperature, top-k, top-p, repetition penalty, seed, device, started/completed timestamps, duration.
- **software**: Python version, PyTorch version, OS platform.

### 2. `statistics.json`
Aggregate evaluation metrics across all evaluated prompts:
- **prompt_tokens**: Total, average, min, max.
- **generated_tokens**: Total, average, min, max.
- **generation**: Total seconds, average seconds, tokens per second.
- **termination**: EOS count, max tokens count, empty generation count.
- **token_statistics**: Unique generated token count, repeated token count, repetition rate.
- **decode**: Roundtrip success count, roundtrip failure count.
- **categories**: Per-category breakdown of prompt count, avg tokens, speed, repetition rate, and EOS count.

### 3. `prompts/<prompt_id>/result.json`
Compact human-readable prompt result:
- **generation**: Full text, generated text only, finish reason (`eos` or `max_tokens`), token count, elapsed seconds, tokens/second.
- **tokenization**: Prompt token count, generated token count, total tokens, prompt token IDs, generated token IDs.
- **decode**: Roundtrip decoding success boolean, original prompt, decoded prompt.

### 4. `prompts/<prompt_id>/tokens.json`
Detailed token-level diagnostics for debugging tokenizer and probability distribution:
- **prompt_tokens**: Position, token ID, safe token string representation.
- **generated_tokens**: Position, token ID, safe token string, probability, log probability, rank in vocabulary, and `top_candidates` array (top 10 token IDs, strings, and probabilities).

### 5. `manifest.json`
Unified registry at `evaluations/v1/manifest.json` automatically updated after successful evaluations:
```json
{
  "version": "1.0",
  "evaluations": [
    {
      "step": 4000,
      "path": "step_4000",
      "created_at": "2026-08-10T12:00:55.482537+00:00",
      "prompt_count": 9,
      "validation_loss": 2.14
    },
    {
      "step": 11000,
      "path": "step_11000",
      "created_at": "2026-08-10T12:01:09.706123+00:00",
      "prompt_count": 9,
      "validation_loss": 1.92
    }
  ]
}
```

---

## ⚙️ CLI Flags Reference (`evaluate_model.py`)

| Flag | Type | Default | Description |
|:---|:---|:---|:---|
| `--checkpoint`, `-c` | `str` | *Required* | Path to PyTorch model checkpoint (`.pt`). |
| `--tokenizer`, `-t` | `str` | `models/v1/tokenizer` | Path to trained tokenizer directory. |
| `--prompts`, `-p` | `str` | `evaluation-config/prompts.json` | Path to evaluation prompt benchmark JSON file. |
| `--output`, `-o` | `str` | `evaluations/v1` | Base output directory for step evaluations. |
| `--max-new-tokens`, `-n`| `int` | `100` | Maximum new tokens to generate per prompt. |
| `--temperature` | `float` | `0.7` | Sampling temperature (`0.0` = deterministic greedy). |
| `--top-k` | `int` | `50` | Top-K sampling cutoff. |
| `--top-p` | `float` | `0.9` | Top-P nucleus sampling cutoff. |
| `--repetition-penalty` | `float` | `1.2` | Repetition penalty scale factor. |
| `--top-candidates` | `int` | `10` | Top N candidate tokens recorded per generated position. |
| `--limit` | `int` | `None` | Evaluate only the first N prompts. |
| `--category` | `str` | `None` | Filter evaluation to a specific category (e.g. `completion`, `code`). |
| `--prompt-id` | `str` | `None` | Evaluate a single prompt ID (e.g. `completion_001`). |
| `--overwrite` | `flag` | `False` | Overwrite existing step directory if present. |
| `--seed` | `int` | `None` | Random seed for reproducible sampling runs. |

---

## 📊 Side-by-Side Checkpoint Comparison (`compare_evaluations.py`)

Run `compare_evaluations.py` to compare performance metrics and generated prompt outputs side-by-side:

```bash
PYTHONPATH=. python3 compare_evaluations.py \
    evaluations/v1/step_4000 \
    evaluations/v1/step_7000 \
    evaluations/v1/step_11000
```

### Comparison Output Features:
1. **Summary Metrics Table**: Compares validation loss, epoch, prompt count, avg generated tokens, generation speed, repetition rate, EOS count, and roundtrip failures across steps.
2. **Per-Category Speed & Repetition**: Compares generation speed and repetition rates per prompt category.
3. **Side-by-Side Text Output**: Displays the text generated for identical prompts across all compared steps.
