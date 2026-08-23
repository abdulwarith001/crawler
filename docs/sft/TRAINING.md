# 🧠 Stage 2: SFT Model Training & Optimization Guide

This guide documents the Stage 2 Supervised Fine-Tuning (SFT) training pipeline for teaching a pretrained base language model how to follow instructions and engage in multi-turn dialogue.

---

## 🎯 Key Training Invariants

### 1. Assistant-Only Loss Masking (`-100` targets)
In autoregressive pre-training, the model computes loss across every token. In SFT, we **only compute cross-entropy loss on the assistant's tokens**.
* System prompts, user queries, role headers, and padding tokens are masked to `-100` (PyTorch's default `ignore_index`).
* The model is evaluated strictly on how accurately it generates responses, without penalizing user prompts.

### 2. Multi-Turn Role Formatting & ChatML
Conversations are encoded into clean token sequences using explicit role demarcation:
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
How do I compute factorial in Python?<|im_end|>
<|im_start|>assistant
def factorial(n):
    return 1 if n <= 1 else n * factorial(n - 1)<|im_end|>
```

### 3. Shifted Causal Cross-Entropy Loss
Labels are right-shifted relative to inputs:
* `input_ids`: tokens $[0 \dots N-2]$
* `target_ids`: tokens $[1 \dots N-1]$ (with prompt tokens set to `-100`)

---

## ⚙️ Configuration (`config/yaml/sft.yaml`)

```yaml
# --- Model & Checkpoint Settings ---
checkpoint: checkpoints/v2/best_checkpoint_medium.pt
preset: medium
tokenizer: models/v2/tokenizer
context_length: 2048

# --- Dataset Paths ---
dataset: output/sft/final/train.jsonl
val_dataset: output/sft/final/validation.jsonl

# --- Memory & Optimization ---
batch_size: 2
gradient_accumulation_steps: 16
gradient_checkpointing: true

# --- Training Execution ---
epochs: 3
learning_rate: 2e-5
eval_interval: 50
checkpoint_interval: 100
output_dir: checkpoints/v2_sft
```

---

## 🚀 Execution Commands

### 1. Launch SFT Training:
```bash
PYTHONPATH=. python3 -m cli.sft.train.train_sft --config config/yaml/sft.yaml
```

### 2. Visually Inspect Token Masking:
Verify that prompt tokens are colored/masked and assistant tokens are active for loss:
```bash
PYTHONPATH=. python3 -m cli.sft.train.inspect_sft_sample --dataset output/sft/final/train.jsonl --tokenizer models/v2/tokenizer --index 0
```

### 3. Evaluate SFT Checkpoints:
```bash
PYTHONPATH=. python3 -m cli.sft.train.evaluate_sft --checkpoint checkpoints/v2_sft/best_sft_checkpoint.pt --config config/yaml/sft.yaml
```

### 4. Interactive Streaming Multi-Turn Terminal Chat:
```bash
PYTHONPATH=. python3 -m cli.generate.chat --checkpoint checkpoints/v2_sft/best_sft_checkpoint.pt --tokenizer models/v2/tokenizer
```

---

## 📊 Evaluation & Stopping Criteria
* **Validation Loss Plateau:** SFT typically converges rapidly (1–3 epochs). Stop if validation loss ceases to decrease to avoid catastrophic forgetting of base model world knowledge.
* **Repetition Ratio Check:** Monitor generated responses with `cli/generate/chat.py` to confirm zero degenerate repetitive looping.
