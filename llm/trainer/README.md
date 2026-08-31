# Trainer & Distributed Infrastructure (`llm/trainer`)

The **Trainer Subsystem** orchestrates single-process and multi-GPU distributed pre-training for custom GPT architectures. It supports **PyTorch FSDP (Fully Sharded Data Parallel / ZeRO-3 equivalent)**, **Distributed Data Parallel (DDP)**, **Activation Checkpointing**, **Pilot Pre-Training Diagnostics**, and **Model FLOPs Utilization (MFU) Tracking**.

---

## 1. Key Components

### A. Distributed & Memory Optimization (`distributed.py`)
* **`wrap_distributed_model()`**:
  * Auto-wraps model across `GPTTransformerBlock` boundaries.
  * In multi-GPU environments, configures PyTorch **FSDP** with `ShardingStrategy.FULL_SHARD` (ZeRO-3 equivalent), sharding parameters, gradients, and optimizer states across all available GPUs.
  * Configures `MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)`.
  * Falls back to standard PyTorch DDP for smaller clusters.
* **`apply_activation_checkpointing_to_model()`**:
  * Applies `torch.utils.checkpoint.checkpoint` to each `GPTTransformerBlock`.
  * Recomputes activations on the backward pass, reducing peak activation VRAM by **~70%**.
* **`unwrap_model()`**: Safely unwraps FSDP/DDP/Compiled models for clean checkpoint saving and inference.

### B. Analytical FLOPs & MFU Profiler (`benchmark.py`)
Estimates theoretical FLOPs per token and calculates hardware efficiency:

$$\text{FLOPs/token} = 6N + 12 L \cdot h_q \cdot d_k \cdot L_{\text{ctx}}$$

$$\text{MFU} = \frac{\text{Tokens/sec} \times \text{FLOPs/token}}{\text{Total Cluster Peak FLOPs/sec}}$$

### C. Automated Pilot Validator (`pilot_validator.py`)
Self-contained diagnostic pipeline that runs a fast 10–20 step pilot pre-training dry-run:
* Verifies numerical convergence (monotonically descending loss).
* Asserts 0 NaNs and 0 Infs in activations and gradients.
* Verifies memory stability and checkpoint serialization.

---

## 2. Running Pilot Diagnostics via CLI

```bash
# Run a 10-step pilot dry run on the 500M preset
PYTHONPATH=. python3 cli/pretraining/validate_pilot.py --preset 500m --steps 10 --batch-size 2 --context-length 64

# Run pilot on 1B preset
PYTHONPATH=. python3 cli/pretraining/validate_pilot.py --preset 1b --steps 5
```
