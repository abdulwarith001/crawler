# Automated Model Evaluation & Comparison — Deep Dive Guide

This document provides a comprehensive, file-by-file breakdown of the **GPT Model Evaluation & Benchmarking System**, how to compare multiple training steps side-by-side, how backup integration works, and what happens before, during, and after an evaluation run.

---

## 🔍 Part 1: How to Compare Two (or More) Checkpoint Steps

You can compare any two or more evaluation step directories using `compare_evaluations.py`:

```bash
PYTHONPATH=. python3 compare_evaluations.py \
    evaluations/v1/step_11000 \
    evaluations/v1/step_15000
```

### What `compare_evaluations.py` compares:

1. **Overall Training Progress & Quality**:
   - **Validation / Best Loss**: Shows whether loss dropped between steps.
   - **Epoch & Evaluated Prompts**: Confirms prompt count consistency.
   - **Successful / Failed Count**: Highlights any execution errors.

2. **Generation Performance & Repetition**:
   - **Average Generated Tokens**: Length of completions.
   - **Generation Speed**: Measured in tokens/second (`tok/s`).
   - **Repetition Rate**: Percentage of repeated token sequences.
   - **EOS Terminations**: Count of prompts that stopped naturally at `<eos>`.
   - **Empty Generations**: Count of 0-token completions.
   - **Roundtrip Failures**: Count of tokenizer decoding mismatches.

3. **Per-Category Speed & Repetition**:
   - Compares generation throughput and repetition rate across categories (`completion`, `code`, `technical`, `general`).

4. **Side-by-Side Prompt Output Diff**:
   - Displays the generated text side-by-side for the **exact same prompt** across checkpoints so you can observe generation quality improvements directly:

```
PROMPT [code_001]: 'def fibonacci(n):'
-----------------------------------------------------------------------------------------------
  Step 11000  ➔ def fibonacci(n): return n if n <= 1 else fibonacci(n-1)...
  Step 15000  ➔ def fibonacci(n): if n <= 0: return 0; a, b = 0, 1...
```

---

## 🚀 Part 2: How the Evaluation System Works

### 1. Step Resolution Order
When given a checkpoint path (e.g. `checkpoints/v1/checkpoint_medium_step_11000.pt`):
1. Reads PyTorch checkpoint `dict["step"]` if present.
2. Extracts numeric step from filename regex (`step_(\d+)`).
3. Defaults safely to `0` with `step_source: "unknown"`.

### 2. Auto-regressive Generation Engine (`llm/evaluation/generation_diagnostics.py`)
- **Greedy Decoding (`temperature=0.0`)**: Uses deterministic `argmax` without sampling or random seed variance.
- **Sampling (`temperature>0.0`)**: Applies temperature scaling, top-k, top-p, and repetition penalty.
- **Per-Token Diagnostics**: For every generated token, computes softmax probability, log probability, 1-indexed rank in the un-filtered vocabulary, and extracts the top 10 candidate tokens.
- **Roundtrip Validation**: Encodes prompt string -> decodes prompt token IDs -> verifies string match.

---

## 📄 Part 3: What Every File Means & Contains

When an evaluation completes, files are organized into step-isolated directories:

```
evaluations/
└── v1/
    ├── manifest.json
    └── step_11000/
        ├── metadata.json
        ├── statistics.json
        ├── prompts.json
        └── prompts/
            ├── completion_001/
            │   ├── result.json
            │   └── tokens.json
            └── ...
```

### 1. `evaluations/v1/manifest.json` (Unified Evaluation Registry)
- **What it is**: Global registry tracking all completed evaluations under `evaluations/v1/`.
- **Key fields**: `step`, `path`, `created_at`, `prompt_count`, `validation_loss`.
- **Purpose**: Gives an immediate summary of evaluated steps without needing to open subdirectories.

### 2. `evaluations/v1/step_11000/metadata.json` (Audit & Environment Trail)
- **What it is**: Complete record of model architecture, checkpoint weights, tokenizer files, evaluation parameters, and runtime environment.
- **Key fields**:
  - `checkpoint`: `path`, `filename`, `step`, `file_size_bytes`, `sha256`, `best_loss`, `val_loss`, `epoch`.
  - `model`: `preset`, `vocab_size`, `context_length`, `parameter_count`, `architecture`.
  - `tokenizer`: `path`, `vocab_size`, `sha256`.
  - `evaluation`: `prompt_file`, `prompt_count`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, `device`, `started_at`, `completed_at`, `duration_seconds`.
  - `software`: Python version, PyTorch version, OS platform.

### 3. `evaluations/v1/step_11000/statistics.json` (Aggregate Metrics)
- **What it is**: High-level benchmark summary across all evaluated prompts and individual categories.
- **Key fields**:
  - `prompt_tokens`: `total`, `average`, `min`, `max`.
  - `generated_tokens`: `total`, `average`, `min`, `max`.
  - `generation`: `total_seconds`, `average_seconds`, `tokens_per_second`.
  - `termination`: `eos_count`, `max_tokens_count`, `empty_generation_count`.
  - `token_statistics`: `unique_generated_tokens`, `repeated_token_count`, `repetition_rate`.
  - `decode`: `roundtrip_success_count`, `roundtrip_failure_count`.
  - `categories`: Per-category metrics (`completion`, `code`, `technical`, `general`).

### 4. `evaluations/v1/step_11000/prompts.json` (Prompt Suite Snapshot)
- **What it is**: Immutable copy of the exact prompt set evaluated for this step.

### 5. `prompts/<prompt_id>/result.json` (Compact Prompt Result)
- **What it is**: Clean, readable output for one prompt.
- **Key fields**:
  - `generation`: `text`, `generated_text_only`, `finish_reason`, `generated_token_count`, `elapsed_seconds`, `tokens_per_second`.
  - `tokenization`: `prompt_token_count`, `generated_token_count`, `total_token_count`, `prompt_ids`, `generated_ids`.
  - `decode`: `roundtrip_success`, `original_prompt`, `decoded_prompt`.

### 6. `prompts/<prompt_id>/tokens.json` (Deep Token Diagnostic Log)
- **What it is**: Per-token diagnostic inspection file for debugging model confidence and tokenizer behavior.
- **Key fields**:
  - `prompt_tokens`: Token position, token ID, safe token string.
  - `generated_tokens`: Position, token ID, token string, probability, log_probability, rank, and top 10 candidates (`token_id`, `token`, `probability`).

---

## 🛠️ Part 4: How to Run Evaluations & Compare

### 1. Basic Evaluation
```bash
PYTHONPATH=. python3 evaluate_model.py \
    --checkpoint checkpoints/v1/checkpoint_medium_step_11000.pt \
    --tokenizer models/v1/tokenizer
```

### 2. Custom Prompt Suite & Overwrite Guard
```bash
PYTHONPATH=. python3 evaluate_model.py \
    --checkpoint checkpoints/v1/checkpoint_medium_step_11000.pt \
    --tokenizer models/v1/tokenizer \
    --prompts evaluation-config/prompts.json \
    --output evaluations/v1 \
    --overwrite
```

### 3. Step Comparison
```bash
PYTHONPATH=. python3 compare_evaluations.py \
    evaluations/v1/step_11000 \
    evaluations/v1/step_15000
```

---

## 💾 Part 5: Backup Integration & What Happens After It Runs

### 1. Automatic Backup Integration (`backup/backup_config.json`)
The `evaluations/` directory is registered as an official backup stage in `backup/backup_config.json`:

```json
"evaluations": {
  "enabled": true,
  "description": "Automated evaluation benchmarks, diagnostic logs, and side-by-side results",
  "paths": ["evaluations"]
}
```

When you run remote backup to Hugging Face:
```bash
python3 backup/backup.py --repo your-username/crawler-backup --private
```
or when `auto_backup.py` background daemon runs, all evaluation artifacts (`evaluations/v1/step_<N>/`) are automatically uploaded and synced to your private Hugging Face repository!

### 2. What Happens After Evaluation Runs:
1. `evaluations/v1/step_<N>/` directory is populated with `metadata.json`, `statistics.json`, `prompts.json`, and prompt result subdirectories.
2. `evaluations/v1/manifest.json` is updated with the new step entry.
3. Summary benchmark metrics and tokens/second speed are printed to the terminal.
4. You can compare the new step against earlier steps using `compare_evaluations.py`.
5. Running remote backup syncs the evaluation benchmarks alongside checkpoints and models.
