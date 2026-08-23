# 🧠 Stage 2: SFT Model Training & Multi-GPU Optimization Guide (Nylon V1)

This guide documents the Stage 2 Supervised Fine-Tuning (SFT) training pipeline for transforming a pretrained base language model into **Nylon V1**, an instruction-following conversational assistant created by **Abdulwarith**.

---

## 🎯 Key Training Invariants

### 1. Assistant-Only Loss Masking (`-100` targets)
In autoregressive pre-training, the model computes loss across every token. In SFT, we **only compute cross-entropy loss on the assistant's tokens**.
* System prompts, user queries, role headers (`System:`, `User:`, `Assistant:`), and padding tokens are masked to `-100` (PyTorch's default `ignore_index`).
* The model is optimized strictly for generating helpful responses and the terminating `<eos>` token, without penalizing user prompts.

### 2. Multi-Turn Role Formatting & BPE Compatibility
Conversations are encoded into clean token sequences using explicit role headers matching the Stage 1 vocabulary:
```text
System: You are Nylon V1, an open-weights foundation model created by Abdulwarith.

User: Write a binary search algorithm in Python.

Assistant: Here is the binary search function:
```python
def binary_search(arr, target):
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
```<eos>
```

### 3. Causal Shift Alignment (`shift_labels=True`)
`GPTCrossEntropyLoss` aligns predictions so that position $t$ predicts target token $t+1$. The prompt boundary token (the space after `Assistant: `) predicts the first response token, preventing identity copying and collapse.

### 4. Dynamic Padding Batch Collation
[`llm/sft/train/collate.py`](file:///Users/engmare/personal-projects/crawler/llm/sft/train/collate.py) dynamically pads sequences to the longest sequence *in the current batch* rather than static 2048 padding, saving 40–60% of computation time.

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

# --- Optimization & Learning Rate ---
learning_rate: 2.0e-5
min_learning_rate: 2.0e-6
weight_decay: 0.1
warmup_steps: 100
gradient_clipping: 1.0

# --- Batch Size & Memory Management ---
batch_size: 2
gradient_accumulation_steps: 16
gradient_checkpointing: true

# --- Training Intervals & Versioning ---
epochs: 3
eval_interval: 50
checkpoint_interval: 100
version: nylon_v1_sft
output_dir: checkpoints
```

---

## 🚀 Execution Commands

### 1. Single-GPU / Local Training:
```bash
PYTHONPATH=. python3 -m cli.sft.train.train_sft --config config/yaml/sft.yaml
```

### 2. Multi-GPU Distributed Data Parallel (DDP) Training:
```bash
# 2 GPUs:
PYTHONPATH=. torchrun --nproc_per_node=2 -m cli.sft.train.train_sft --config config/yaml/sft.yaml

# 4 GPUs:
PYTHONPATH=. torchrun --nproc_per_node=4 -m cli.sft.train.train_sft --config config/yaml/sft.yaml

# 8 GPUs (Full Node):
PYTHONPATH=. torchrun --nproc_per_node=8 -m cli.sft.train.train_sft --config config/yaml/sft.yaml
```

### 3. Run Post-SFT Benchmarking & Evaluation:
```bash
PYTHONPATH=. python3 -m cli.sft.eval --config config/yaml/sft_eval.yaml
```

### 4. Interactive Streaming Multi-Turn Terminal Chat:
```bash
PYTHONPATH=. python3 -m cli.generate.chat --checkpoint checkpoints/nylon_v1_sft/best_checkpoint_medium.pt --tokenizer models/v2/tokenizer
```

---

## 📊 Distributed Scaling Math

| GPU Setup | Micro-Batch | Grad Accum | World Size | Effective Batch Size | Tokens / Optimizer Step |
|---|:---:|:---:|:---:|:---:|:---:|
| **1 GPU** | 2 | 16 | 1 | **32 sequences** | ~65,536 tokens |
| **2 GPUs** | 2 | 16 | 2 | **64 sequences** | ~131,072 tokens |
| **4 GPUs** | 2 | 16 | 4 | **128 sequences** | ~262,144 tokens |
| **8 GPUs** | 2 | 8 | 8 | **128 sequences** | ~262,144 tokens |
