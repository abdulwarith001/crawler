# 💰 Budget-Chunked Pre-Training & Graceful Resumption Runbook

This guide details how to train **Nylon 1.35B** (1,350,666,240 total parameters; 1,082,228,736 non-embedding) intermittently in modular budget chunks ($100–$250) without losing training progress, skipping data, or duplicating tokens.

---

## 🧭 Overview & Core Architecture

In modern pre-training, calendar time does not affect model convergence. Training for 10 hours today, pausing, and resuming for 8 hours next week from an exact checkpoint is **100% mathematically equivalent** to training 18 hours continuously.

Your codebase tracks the training universe across 5 critical dimensions:
1. **Model Weights** (`model_state_dict`): Float32/BFloat16 neural network parameters.
2. **Optimizer Moments** (`optimizer_state_dict`): AdamW first ($m_t$) and second ($v_t$) momentum buffers so gradient momentum does not stutter or reset.
3. **Learning Rate Curve** (`scheduler_state_dict`): Cosine schedule step position so LR does not re-warm up.
4. **Multi-Rank RNG** (`rng_states`): Multi-GPU seed state for deterministic data sampling.
5. **Dataset Streaming Cursor** (`dataset_state`):
   - `epoch`: Active epoch.
   - `shard_idx`: Active binary shard file (e.g. Shard 142 of 2400).
   - `token_offset`: Exact byte/token offset inside that file (e.g. token 31,457,280).
   - `samples_yielded`: Total mini-batches consumed.

---

## ⚡ Empirical Hardware Benchmarks & 8× H100 Scaling

Empirically benchmarked on single H100 SXM 80GB (`batch_size: 4`, context 4,096):
- **Single H100 Throughput**: **~39,800 tokens/sec**
- **VRAM Footprint**: **~38 GB / 80 GB** (leaving 42 GB headroom, zero OOM risk)
- **Global Batch Invariant**: 512 sequences = **2,097,152 tokens/optimizer step**

When scaling to an 8× H100 cluster, all-reduce gradient communication overhead introduces a scaling efficiency factor. For a $100 budget sprint ($28/hr rate $\to$ 3h 14m net training after 20-min safety buffer):

| 8× H100 Scaling Efficiency | Cluster Throughput | Seconds / Step | $100 Sprint Tokens | Sprint Steps |
| -------------------------: | -----------------: | -------------: | -----------------: | -----------: |
|                        70% |         223k tok/s |          ~9.4s |             ~2.60B |        1,239 |
|                        80% |         255k tok/s |          ~8.2s |             ~2.97B |        1,417 |
|                        85% |         270k tok/s |          ~7.8s |             ~3.15B |        1,501 |
|          **88% (Default)** |     **280k tok/s** |      **~7.5s** |         **~3.26B** |    **1,556** |
|                        90% |         286k tok/s |          ~7.3s |             ~3.34B |        1,590 |
|                        95% |         302k tok/s |          ~6.9s |             ~3.52B |        1,680 |
|         100% (Ceiling Max) |         318k tok/s |          ~6.6s |             ~3.71B |        1,768 |

> [!NOTE]
> `cli/pretraining/budget_calculator.py` defaults conservatively to **280,000 tok/s** (~88% efficiency). Pass `--tokens-per-sec 318000` to calculate against the perfect theoretical ceiling.

---

## 🛠️ Phase 1: Pre-Sharding on Cheap CPU / Storage (~$15 – $20)

> [!IMPORTANT]
> **Never pay $22/hr GPU rates to tokenize text.** Always generate your `.bin` shards on a cheap CPU instance or a low-cost pod ($0.20–$0.29/hr), then upload them to permanent storage.

### 1. Generate Shards
```bash
# Option A: 3.5B Token Pilot (70 shards @ 50M tokens/shard)
PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/stage1/data_pipeline_pilot.yaml

# Option B: Full 120B Stage 1 Dataset (2,400 shards @ 50M tokens/shard)
PYTHONPATH=. python3 cli/data/curate_and_shard.py --config config/yaml/stage1/data_pipeline.yaml
```

### 2. Backup Shards & Tokenizer to Hugging Face Hub (Private Dataset)
Once shards are created in `data/shards/`, push both the binary shards and the tokenizer models (`models/`) using the built-in backup engine:

```bash
# Set HF token if not already in .env
export HF_TOKEN="hf_..."

# Back up binary shards AND tokenizer models (includes SHA-256 validation & automatic retries)
python3 backup/backup.py --only binary_data models --repo <your-hf-username>/crawler-backup --private
```

---

## 🛑 Phase 2: How to Stop a GPU Run Before Your Balance Runs Out

When you rent an 8x H100 or 8x RTX 4090 node and your balance is getting low, **never abruptly terminate the instance or pull the plug**. Abrupt termination corrupts `.pt` files.

Use one of these **3 graceful stop mechanisms**:

### Method 1: File-Based Stop Trigger (Recommended — Clean & Hands-Off)
While training is running in the background or in `tmux`, open a second terminal or run:

```bash
touch training/STOP
```
*(or `touch checkpoints/v1/STOP`)*

**What the Trainer does immediately**:
- Detects the `STOP` file at the end of the current micro-step.
- Finishes the active gradient accumulation step.
- Saves an emergency checkpoint: `checkpoints/v1/checkpoint_nylon-1.35b_emergency_step_<step>.pt`.
- Flushes the exact `dataset_state` (`shard_idx`, `token_offset`) to disk.
- Removes the `STOP` file and exits cleanly.

### Method 2: Keyboard Interrupt (`Ctrl + C`)
If you are running the process interactively in your foreground shell:
- Press **`Ctrl + C`** once.
- The built-in signal handler catches `SIGINT`:
  ```text
  [Trainer] SIGINT received — graceful shutdown requested. Pressing Ctrl+C again will be ignored until checkpointing completes.
  [Trainer] Reached safe optimizer step 1520. Saving emergency checkpoint...
  ```
- It finishes the step, writes the emergency checkpoint, and shuts down safely.

### Method 3: Pre-set Step Limit (`max_steps` — Set and Sleep)
Use the built-in **Budget Sprint Calculator** in either direction—from a dollar budget (`--budget`) or from a target token count (`--target-tokens`):

```bash
# Forward mode: Calculate steps for a $100 budget on an 8x H100 node ($20.00/hr) and auto-apply to train.yaml:
python3 cli/pretraining/budget_calculator.py --budget 100 --hourly-rate 20.0 --apply

# Reverse mode: Calculate required dollar funding & steps for a 10B-token sprint (supports 10B, 500M, 1.5B, or raw integers):
python3 cli/pretraining/budget_calculator.py --target-tokens 10B --hourly-rate 20.0 --apply

# Resuming an existing checkpoint? Pass --checkpoint to add onto your current step:
python3 cli/pretraining/budget_calculator.py --budget 100 --hourly-rate 20.0 --checkpoint checkpoints/v3_base/v3/latest.pt --apply
```

**What the Budget Calculator does**:
- Supports both **forward budgeting** (`--budget` → steps & tokens) and **reverse funding estimation** (`--target-tokens` → required USD funding & steps).
- Automatically reserves a **20-minute safety buffer** for emergency checkpoint saving and Hugging Face uploading so your balance never hits \$0.00 mid-step.
- Calculates exact seconds, steps, and tokens achievable.
- Automatically writes `max_steps: <target>` into `config/yaml/stage1/train.yaml` when `--apply` is passed.
- When `max_steps` is reached, the trainer flushes checkpoints to disk and exits cleanly.


---

## ☁️ Phase 3: Sync Checkpoints to Hugging Face Before Deleting the Pod

Before you destroy or terminate the rented GPU instance, push the saved checkpoint using the built-in backup utility:

```bash
# Upload versioned checkpoints and training states with SHA-256 validation
python3 backup/backup.py --only checkpoints --repo <your-hf-username>/crawler-backup --private
```

Once the upload completes, **terminate the GPU pod**. Your spending drops to **$0.00** while you prepare for your next fundraising round.

---

## 🔄 Phase 4: Resuming in Your Next Sprint ($100–$250)

Because your Docker container has all dependencies, CUDA libraries, and repository code pre-baked, your routine every time you boot a fresh GPU pod is just **3 simple commands**:

```bash
cd /workspace/crawler

# 1. Restore shards, latest checkpoint, and tokenizer from Hugging Face (~2 mins)
python3 backup/restore.py --only binary_data checkpoints models --repo <your-hf-username>/crawler-backup

# 2. Calculate and lock max_steps for your budget (e.g. $100 on an 8x H100 node @ $23.17/hr)
#    (Pass --checkpoint to automatically add new steps to your latest checkpoint)
python3 cli/pretraining/budget_calculator.py --budget 100 --hourly-rate 23.17 --apply

# 3. Launch distributed training!
bash bin/train_ddp.sh config/yaml/stage1/train.yaml
```

*(Note: For your very first run with no checkpoint yet, restore with `--only binary_data models` and point `resume_checkpoint: null` in `config/yaml/stage1/train.yaml`).*


### 4. Verification of Resumption & Strict Topology Lock
In the training logs, look for:
```text
[Trainer] Resuming from checkpoint: checkpoints/v1/checkpoint_nylon-1.35b_emergency_step_1520.pt
[Dataset Rank 0] Resumed streaming pointer at Shard 18, Token Offset 14,285,120.
[Dataset Rank 1] Resumed streaming pointer at Shard 18, Token Offset 14,285,120.
...
[Trainer] Resumed cumulative active training duration: 11.25 hours (40,500.0s)
```

> [!IMPORTANT]
> **Strict Topology Lock Policy**:
> Resuming requires the **exact same GPU count** (`world_size = 8`).
> - `8x H100` $\rightarrow$ `8x H100` : **Allowed** ✅
> - `8x H100` $\rightarrow$ `8x A100` : **Allowed** ✅
> - `8x H100` $\rightarrow$ `8x RTX 5090` : **Allowed** ✅
> - `8x H100` $\rightarrow$ `4x / 2x / 1x GPU` : **Strictly Rejected with CheckpointError** ❌
> This guarantees that shard partitioning across ranks remains 100% invariant without a single token of drift.

> [!IMPORTANT]
> **Shard Immutability Lock**:
> Resuming validates that the underlying shard manifest on disk is identical to the run that created the checkpoint.
> - Checkpoints store `shard_count` and a SHA-256 `shard_fingerprint` of all sorted shard filenames.
> - If any shard file is missing, extra, renamed, or replaced, resumption halts immediately with `DatasetError`.
> - This prevents round-robin index desynchronization (`i % world_size`) across multi-GPU nodes.


