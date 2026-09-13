# 🚀 Multi-GPU Distributed Data Parallel (DDP) Training Guide

Production guide for training the **V2 339M GPT Foundation Model** across single-GPU, dual-GPU, quad-GPU, and octa-GPU nodes with PyTorch `DistributedDataParallel` (DDP) and `torchrun`.

---

## 📋 Table of Contents
1. [Architecture & Zero-RAM Duplication](#1-architecture--zero-ram-duplication)
2. [Configuration Reference (`config/yaml/train.yaml`)](#2-configuration-reference-configyamlv2yaml)
3. [Global Batch Size & Invariant Calculation](#3-global-batch-size--invariant-calculation)
4. [Launch Commands (RunPod & Local)](#4-launch-commands-runpod--local)
5. [Checkpointing, Step-Level Resume & Fault Tolerance](#5-checkpointing-step-level-resume--fault-tolerance)
6. [Live Metrics, Diagnostics & Scaling Efficiency](#6-live-metrics-diagnostics--scaling-efficiency)

---

## 1. Architecture & Zero-RAM Duplication

```
                               train.bin / validation.bin (Disk)
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
               [Rank 0 (GPU 0)]                                [Rank 1 (GPU 1)]
              read-only np.memmap                             read-only np.memmap
             (Shared Linux Page Cache)                       (Shared Linux Page Cache)
                      │                                               │
             Zero-Drop Shard 0                               Zero-Drop Shard 1
            `global_perm[0::world_size]`                    `global_perm[1::world_size]`
                      │                                               │
               Local Batch = B                                 Local Batch = B
                      │                                               │
             Micro-steps 1..G-1                              Micro-steps 1..G-1
             `with model.no_sync():`                         `with model.no_sync():`
             (No NCCL communication)                         (No NCCL communication)
                      │                                               │
             Final Micro-step G                              Final Micro-step G
             (DDP Auto All-Reduce Gradients) ◄──────────────► (DDP Auto All-Reduce Gradients)
                      │                                               │
             `optimizer.step()`                              `optimizer.step()`
                      │                                               │
    Validation (All-Reduce Loss Sum + Token Count) ◄────────► Validation (All-Reduce Loss Sum + Token Count)
                      │                                               │
             Only Rank 0:                                    Rank 1:
             - Checkpoint Writing                            - Silent Worker
             - Progress Logs & Metrics                       - Barrier Synchronization
             - Scaling Efficiency Reports
```

* **Zero Memory Duplication:** All worker processes memory-map `data/v2/train.bin` directly via `np.memmap`. Physical RAM pages are managed by the unified Linux kernel page cache.
* **Exact Zero-Drop Sharding:** Every sample in the 5.09B-token corpus is trained on **exactly once per epoch globally**. No padding, no dropped samples, zero collisions.

---

## 2. Configuration Reference (`config/yaml/train.yaml`)

```yaml
# Production Stage 1 Pre-training Configuration for V2 339M GPT Foundation Model
preset: medium                      # 339M parameters (24 layers, 1024 embedding, 16 heads)
dataset_dir: data/v2                # Pre-tokenized binary corpus directory (train.bin, validation.bin)
checkpoint_dir: checkpoints         # Output directory for checkpoints
version: v2                         # Run version identifier

# Sequence & Model Configuration
context_length: 2048                # 2,048 tokens per sequence window
tokenizer_path: models/v2/tokenizer # 32,768 vocabulary BPE tokenizer

# Batch Size Invariant Configuration
batch_size: 2                       # Micro-batch size per individual GPU
global_batch_size: 16               # Fixed total sequences per optimizer update (across all GPUs and steps)

# Optimization Hyperparameters
learning_rate: 1e-4                 # Peak AdamW learning rate with warmup cosine decay
epochs: 1                           # 1 full epoch over 5.09B tokens
seed: 42                            # Deterministic global seed
max_checkpoints: 3                  # Rolling step checkpoint retention
mixed_precision: bf16               # Brain Float 16 mixed precision on Ampere/Ada/Hopper
compile: true                       # Enable torch.compile() graph fusion
```

---

## 3. Global Batch Size & Invariant Calculation

To ensure training dynamics (loss curves, learning rate scale, gradient noise) remain **100% identical** whether running on 1, 2, 4, or 8 GPUs:

### Formula:
$$\text{Gradient Accumulation Steps } (G) = \frac{\text{Global Batch Size}}{\text{Per-GPU Batch Size } (B_{\text{local}}) \times \text{World Size } (N)}$$

$$\text{Tokens per Optimizer Step} = \text{Global Batch Size} \times \text{Context Length} = 16 \times 2048 = \mathbf{32,768\text{ tokens}}$$

| GPU Count ($N$) | Local Micro-Batch ($B_{\text{local}}$) | Accumulation Steps ($G$) | Global Batch ($B_{\text{global}}$) | Tokens / Step | Optimization Dynamics |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **1 GPU** | 2 | 8 | 16 | 32,768 | **Identical** |
| **2 GPUs** | 2 | 4 | 16 | 32,768 | **Identical** |
| **4 GPUs** | 2 | 2 | 16 | 32,768 | **Identical** |
| **8 GPUs** | 2 | 1 | 16 | 32,768 | **Identical** |

> [!IMPORTANT]
> **Strict Divisibility Invariant:** The engine asserts `assert global_batch_size % (batch_size * world_size) == 0`. If hardware configurations do not divide evenly, it halts immediately rather than silently altering training hyperparameters.

---

## 4. Launch Commands (RunPod & Local)

### 🟢 Multi-GPU Auto-Detection (All Available GPUs on Pod):
```bash
torchrun \
  --standalone \
  --nproc_per_node=gpu \
  cli/pretraining/train.py \
  --config config/yaml/train.yaml
```

### 🔵 Explicit Multi-GPU Launch (e.g. 4× A40 / 4× RTX 4090):
```bash
torchrun \
  --standalone \
  --nproc_per_node=4 \
  cli/pretraining/train.py \
  --config config/yaml/train.yaml
```

### 🟡 Single-GPU Execution (Existing Standard Flow):
```bash
PYTHONPATH=. python3 cli/pretraining/train.py --config config/yaml/train.yaml
```
*(Single-GPU execution automatically bypasses DDP with zero overhead).*

---

## 5. Checkpointing, Step-Level Resume & Fault Tolerance

### Mid-Epoch Resume Command:
If your training job is paused or interrupted, resume seamlessly from any periodic or emergency checkpoint:

```bash
PYTHONPATH=. torchrun \
  --standalone \
  --nproc_per_node=gpu \
  cli/pretraining/train.py \
  --config config/yaml/train.yaml \
  --resume checkpoints/v2/checkpoint_medium_emergency_step_17.pt
```

### What Checkpoints Store:
* **Model Weights:** Raw unwrapped weights (compatible with single-GPU inference and evaluation).
* **Optimizer & Scheduler State:** Exact AdamW momentums, variance buffers, and learning rate curve position.
* **Step-Level Sampler Cursor:** `samples_consumed` and `microsteps_consumed`. On resume, the sampler fast-forwards its cursor to ensure **0 repeated samples** and **0 skipped samples**.
* **Multi-Rank RNG States:** Python, NumPy, PyTorch CPU, and PyTorch CUDA RNG states across all ranks.

---

## 6. Dual-Path Graceful Shutdown Architecture

To ensure 100% data integrity and zero broken-pipe errors on multi-GPU training nodes, the engine provides two decoupled shutdown paths:

```
┌─────────────────────────────────────────────────────────────┐
│  PATH A: Primary File-Based Stop (Zero Signals, Code 0)      │
│  PYTHONPATH=. python3 cli/pretraining/stop.py [--wait]      │
│    └─ Writes 'training/STOP' flag file                      │
│    └─ Detected by rank 0 at nearest optimizer step          │
│    └─ Broadcasts shutdown across all ranks                  │
│    └─ Saves emergency checkpoint atomically                 │
│    └─ All ranks synchronize barrier & destroy process group │
│    └─ torchrun exits normally with Code 0                   │
└─────────────────────────────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│  PATH B: Interactive Terminal Fallback (SIGINT / Ctrl+C)    │
│  Ctrl + C (1st)  -> Requests graceful step boundary stop    │
│  Ctrl + C (2nd+) -> Shielded & ignored during disk writing  │
└─────────────────────────────────────────────────────────────┘
```

### Stopping an Active Background / tmux Training Run:
```bash
# In another terminal window or SSH session:
PYTHONPATH=. python3 cli/pretraining/stop.py --wait
```

---

## 7. Live Metrics, Diagnostics & Scaling Efficiency

### Startup Diagnostic Table (Rank 0):
```text
================================================================================
           🚀 MULTI-GPU DISTRIBUTED DATA PARALLEL (DDP) ENGINE
================================================================================
  World Size (Total Ranks) : 4
  Primary Device           : NVIDIA A40
  Per-GPU Micro-Batch Size : 2 sequences (4,096 tokens)
  Gradient Accumulation    : 2 steps
  Effective Global Batch   : 16 sequences (2 x 4 x 2)
  Context Length           : 2048
  Tokens / Optimizer Step  : 32,768 tokens
  Dataset Sharding         : 25.0% per GPU (Non-overlapping, zero RAM duplicate)
  Communication Backend    : NCCL
================================================================================
```

### Step Progress Log:
```text
Step     | Epoch | Train Loss | Eval Loss  | Perplexity | LR         | Grad Norm  | Tokens/sec | ETA     
---------------------------------------------------------------------------------------------------------
500      | 0     | 3.8412     | 3.9102     | 49.91      | 4.95e-5    | 0.8421     | 785,420    | 21h 14m
1000     | 0     | 3.4215     | 3.5110     | 33.48      | 4.90e-5    | 0.7915     | 789,105    | 21h 05m
```

### Multi-GPU Scaling Metrics:
* **Speedup Factor ($S$):** $S = \frac{\text{Throughput}_N}{\text{Throughput}_1}$
* **Scaling Efficiency ($E$):** $E = \frac{S}{N} \times 100\%$ (Target: $\ge 85\% - 95\%$ on NVLink / PCIe Gen4).

---

## 7. Stage 2 SFT Multi-GPU Training (Nylon V1)

Stage 2 Supervised Fine-Tuning supports `torchrun` and `DistributedSampler` directly out of the box:

```bash
# 2 GPUs:
PYTHONPATH=. torchrun --nproc_per_node=2 -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml

# 4 GPUs:
PYTHONPATH=. torchrun --nproc_per_node=4 -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml

# 8 GPUs:
PYTHONPATH=. torchrun --nproc_per_node=8 -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml
```

* **Dynamic Padding Collation**: Scales across all GPUs with `DistributedSampler`.
* **Loss Masking**: Rank-independent `-100` prompt masking.
* **Rank 0 Checkpointing**: Saves unified `checkpoints/nylon_v1_sft/best_checkpoint_medium.pt`.
