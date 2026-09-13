# Model Manifest & Inspection System

> **Purpose**: Automatically captures every detail about a trained model — architecture, dataset, training configuration, hardware, results, and reproducibility metadata — into a single `model_manifest.json` file alongside your checkpoints.

---

## Overview

Every time you run `train.py`, the training pipeline automatically:

1. **Prints a model summary** before training starts (architecture, parameter counts, version)
2. **Embeds the full `model_config`** inside every `.pt` checkpoint for standalone loading
3. **Generates `model_manifest.json`** in `checkpoints/manifest/` after training completes
4. **Auto-increments the model version** — name format is `V{n}_GPT_{PRESET}`, where `PRESET` is the `--preset` flag (e.g. `V1_GPT_SMALL`). For custom architectures that don't match a known preset, it uses the dimensions instead (e.g. `V1_GPT_6L_512D`).

---

## Output Directory Structure

```
checkpoints/
├── v1/
│   ├── best_checkpoint_small.pt        ← contains embedded model_config + model_version
│   ├── checkpoint_small_step_1000.pt
│   ├── checkpoint_small_final.pt
│   └── model_manifest.json             ← isolated metadata manifest for v1
└── v2/
    ├── best_checkpoint_small.pt
    └── model_manifest.json             ← isolated metadata manifest for v2
```

---

## Manifest Contents

The `model_manifest.json` file contains the following sections:

### Model Architecture

| Field | Description | Example |
|:------|:------------|:--------|
| `model_name` | Auto-generated name with version | `V1_GPT_SMALL` |
| `model_version` | Auto-incrementing version | `v1` |
| `preset_name` | Architecture preset used | `small` |
| `total_parameters` | Counted from instantiated model | `124,439,808` |
| `trainable_parameters` | Parameters with `requires_grad=True` | `124,439,808` |
| `non_trainable_parameters` | Frozen parameters | `0` |
| `total_embedding_parameters` | Token + position embedding params | `25,165,824` |
| `vocab_size` | Vocabulary size | `32,000` |
| `embedding_dim` | Hidden dimension (d_model) | `768` |
| `num_layers` | Transformer decoder blocks | `12` |
| `num_heads` | Attention heads | `12` |
| `num_kv_heads` | Key-value heads (same as num_heads) | `12` |
| `head_dim` | Per-head dimension | `64` |
| `mlp_dim` | MLP intermediate dimension | `3,072` |
| `context_length` | Maximum sequence length | `512` |
| `positional_encoding` | Position encoding type | `learned` or `rotary` |
| `normalization` | Normalization layer type | `LayerNorm` |
| `activation` | Activation function | `gelu` |
| `attention_implementation` | Attention backend | `FlashAttention (SDPA)` |
| `dropout` | Dropout probability | `0.1` |
| `tie_embeddings` | Weight tying enabled | `true` |

### Dataset

| Field | Description |
|:------|:------------|
| `corpus_path` | Path to source corpus |
| `corpus_sha256` | SHA-256 hash of corpus |
| `tokenizer_path` | Path to tokenizer |
| `tokenizer_version` | Tokenizer version string |
| `tokenizer_sha256` | SHA-256 hash of tokenizer |
| `vocab_size` | Tokenizer vocabulary size |
| `total_documents` | Total documents in dataset |
| `total_tokens` | Total tokens across all splits |
| `train_tokens` / `validation_tokens` / `test_tokens` | Per-split token counts |
| `dataset_creation_timestamp` | When the dataset was encoded |

### Training Configuration

| Field | Description |
|:------|:------------|
| `optimizer` | Optimizer name (AdamW) |
| `learning_rate` / `min_learning_rate` | Peak and floor learning rates |
| `weight_decay` | Weight decay coefficient |
| `betas` / `epsilon` | AdamW hyperparameters |
| `micro_batch_size` | Per-device batch size |
| `gradient_accumulation_steps` | Accumulation steps |
| `effective_batch_size` | micro × accumulation |
| `epochs` / `max_steps` | Training duration |
| `warmup_steps` | Linear warmup steps |
| `lr_scheduler` | Scheduler type (WarmupCosine) |
| `gradient_clipping` | Max gradient norm |
| `mixed_precision` | AMP mode (no / fp16 / bf16) |
| `seed` | Random seed |
| `checkpoint_frequency` / `evaluation_frequency` / `logging_frequency` | Interval settings |

### Hardware & Runtime

| Field | Description |
|:------|:------------|
| `device` | cuda / mps / cpu |
| `gpu_name` | GPU model name |
| `num_devices` | Number of GPUs |
| `available_memory_gb` | Total GPU memory |
| `pytorch_version` / `python_version` | Software versions |
| `cuda_version` | CUDA toolkit version |
| `training_start_time` / `training_end_time` | ISO timestamps |
| `total_training_duration_human` | Human-readable duration |

### Training Results

| Field | Description |
|:------|:------------|
| `best_train_loss` / `final_train_loss` | Training loss values |
| `best_validation_loss` / `final_validation_loss` | Validation loss values |
| `best_validation_perplexity` | Best validation PPL |
| `total_optimization_steps` | Total optimizer steps |
| `total_tokens_processed` | Total tokens seen |
| `tokens_per_second` | Training throughput |
| `peak_memory_mb` | Peak GPU memory usage |
| `best_checkpoint_path` / `final_checkpoint_path` | Checkpoint file paths |

### Test Evaluation

Populated automatically when you run `evaluate.py` against the test set:

| Field | Description |
|:------|:------------|
| `test_loss` | Cross-entropy loss on test split |
| `test_perplexity` | Perplexity on test split |
| `test_token_count` | Number of test tokens evaluated |
| `evaluation_duration_seconds` | Time taken for evaluation |

### Reproducibility

| Field | Description |
|:------|:------------|
| `git_commit_sha` | Current git commit hash |
| `git_dirty` | Whether working tree has uncommitted changes |
| `random_seed` | Random seed used |
| `model_config` | Complete model configuration dict |
| `training_config` | Complete training configuration dict |
| `dataset_hashes` | SHA-256 hashes of corpus and tokenizer |

---

## Model Versioning

The model name is generated as `V{n}_GPT_{PRESET}` where:
- `{n}` auto-increments by reading the previous `model_manifest.json`
- `{PRESET}` comes from the `--preset` flag, or is inferred from the architecture:

| Preset / Architecture | Layers | Embed Dim | Model Name (v1) |
|:----------------------|:-------|:----------|:----------------|
| `--preset tiny` | 6 | 384 | `V1_GPT_TINY` |
| `--preset small` | 12 | 768 | `V1_GPT_SMALL` |
| `--preset medium` | 24 | 1024 | `V1_GPT_MEDIUM` |
| `--preset large` | 36 | 1280 | `V1_GPT_LARGE` |
| Custom (e.g. 8 layers, 512 dim) | 8 | 512 | `V1_GPT_8L_512D` |

Subsequent training runs auto-increment: `V1_GPT_SMALL` → `V2_GPT_SMALL` → `V3_GPT_SMALL`.

The version is also embedded inside every `.pt` checkpoint file.

---

## Self-Contained Checkpoints

Every `.pt` checkpoint now contains:

```python
checkpoint = {
    "step": 5000,
    "epoch": 3,
    "best_loss": 3.214,
    "model_state_dict": {...},        # Model weights
    "optimizer_state_dict": {...},     # Optimizer state
    "scheduler_state_dict": {...},     # LR scheduler state
    "rng_states": {...},              # Random number generator states
    "config": TrainerConfig(...),      # Training configuration
    "model_config": {...},            # ← NEW: Full model architecture dict
    "model_version": "v2",            # ← NEW: Version string
}
```

This means you can reconstruct the exact model architecture from any checkpoint without needing the current preset definitions:

```python
import torch
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel

ckpt = torch.load("checkpoints/best_checkpoint_small.pt", map_location="cpu", weights_only=False)
config = ModelConfig.from_dict(ckpt["model_config"])
model = GPTModel(config)
model.load_state_dict(ckpt["model_state_dict"])
```

---

## CLI Commands

### Inspect a Checkpoint

```bash
# Auto-discover best checkpoint (searches: best → latest step → final)
python inspect_model.py

# Inspect specific checkpoint
python inspect_model.py --checkpoint checkpoints/best_checkpoint_small.pt

# Output raw JSON instead of formatted report
python inspect_model.py --json
```

**Example output:**

```
══════════════════════════════════════════════════════════════
              MODEL INSPECTION REPORT
══════════════════════════════════════════════════════════════

  📐 Model Architecture
  ────────────────────────────────────────────────────────
     Name                    : V1_GPT_SMALL
     Version                 : v1
     Preset                  : small
     Total Parameters        : 124,439,808 (124.44M)
     Trainable Params        : 124,439,808 (124.44M)
     Non-Trainable           : 0
     Vocab Size              : 32,000
     Embedding Dim           : 768
     Transformer Layers      : 12
     Attention Heads         : 12
     Head Dim                : 64
     MLP Dim                 : 3,072
     Context Length           : 512
     Activation              : GELU
     Weight Tying            : Yes

  📊 Dataset
  ────────────────────────────────────────────────────────
     Total Documents         : 70,713
     Total Tokens            : 178,420,377
     Train Tokens            : 169,492,881
     ...

  📈 Training Results
  ────────────────────────────────────────────────────────
     Best Val Loss           : 3.2145
     Best Val PPL            : 24.87
     Total Steps             : 12,500
     ...

  🔒 Reproducibility
  ────────────────────────────────────────────────────────
     Git Commit              : a1b2c3d4e5f6
     Seed                    : 42

══════════════════════════════════════════════════════════════
```

### Benchmark / Test Evaluation (Language Modeling Suite)

```bash
python3 -m cli.benchmark.run --config config/yaml/benchmark/benchmark.yaml --suite language_modeling
# → Evaluates test perplexity and loss across all domain shards
```

---

## Key Design Decisions

1. **Parameter counts are computed from the live model** using `sum(p.numel() for p in model.parameters())`, not inferred from preset names.
2. **Manifest is saved atomically** using temporary files + `os.replace()` to prevent corruption during writes.
3. **Version auto-detection** reads the previous manifest from disk; if no manifest exists, starts at `v1`.
4. **`inspect_model.py` has a fallback**: if no manifest exists, it reads the embedded `model_config` dict from inside the `.pt` checkpoint file.

---

## Source Files

| File | Role |
|:-----|:-----|
| `llm/trainer/manifest_generator.py` | Core manifest engine (versioning, metadata collection, save/load) |
| `llm/trainer/checkpoint_manager.py` | Checkpoint serialization (embeds model_config + version) |
| `llm/trainer/trainer.py` | Wires manifest into training lifecycle |
| `cli/inspect_model.py` | CLI inspector tool |
| `cli/benchmark/run.py` | Runs language modeling & benchmark evaluations |
