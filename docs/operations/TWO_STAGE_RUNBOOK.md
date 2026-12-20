# 🚀 Two-Stage Pre-training & Tool Data Execution Runbook

This runbook outlines the exact commands to run and their chronological execution order to generate custom enterprise tool data, compile binary shards, train Nylon 1.35B across Stage 1 and Stage 2, and back up artifacts to Hugging Face.

---

## Chronological Workflow Diagram

```mermaid
flowchart TD
    S1["1. Generate Tool Data v2\n(generate_custom_tools.py -> 150M tokens)"] --> B1["2. Backup Tools & Config\n(backup.py)"]
    B1 --> S3["3. Stage 1 Shards Ready on HF\n(120.07B train tokens -> data/shards/stage1)"]
    S3 --> S4["4. Train Stage 1 Foundation\n(Nylon 1.35B on 8x H100 -> checkpoints/v3_base)"]
    S4 --> S5["5. Shard Stage 2 Specialist Data\n(8B tokens across 5 domains -> data/shards/stage2)"]
    S5 --> S6["6. Verify resume_checkpoint in stage2/train.yaml"]
    S6 --> S7["7. Train Stage 2 Annealing\n(Cosine Cooldown -> checkpoints/v3_specialist)"]
    S7 --> S8["8. Final Backup to Hugging Face"]
```

---

## Step 1: Generate Enterprise & Nigerian Ops Custom Tool Data (v2)

Synthesizes multi-turn, multi-tool calling trajectories (interactive dialogue, clarifications, hard negatives, single calls, sequential chains, failure recovery, and parallel calls) across **56 stateful tools in 11 domains** using `deepseek-flash` (`https://api.deepseek.com/v1`), with scenario-family separation and cross-version deduplication against v1.

```bash
# Dry-run first (20 trajectories) to inspect live DeepSeek outputs before full run:
PYTHONPATH=. .venv/bin/python cli/data/generate_custom_tools.py \
  --config config/yaml/tools/custom_tool_generation.yaml \
  --seed 2027 \
  --dedup-against output/custom_tools/anneal.jsonl \
  --max-trajectories 20 \
  --concurrency 8

# Full v2 production run (150M target, 100M minimum floor):
PYTHONPATH=. .venv/bin/python cli/data/generate_custom_tools.py \
  --config config/yaml/tools/custom_tool_generation.yaml \
  --seed 2027 \
  --dedup-against output/custom_tools/anneal.jsonl \
  --concurrency 16 \
  --append
```

- **Configuration**: [`config/yaml/tools/custom_tool_generation.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/tools/custom_tool_generation.yaml)
- **Output Destination** (isolated from v1 `output/custom_tools/`):
  - `output/custom_tools_v2/anneal.jsonl` (75% split — 112.5M tokens for Stage 2 annealing)
  - `output/custom_tools_v2/sft.jsonl` (15% split — 22.5M tokens for Stage 3 SFT)
  - `output/custom_tools_v2/eval.jsonl` (10% split — 15.0M tokens, permanently held-out benchmark)
  - `output/custom_tools_v2/manifest.json` (Token counts, domain/scenario distribution, rejection breakdown)

---

## Step 2: Backup Generated Tool Data & Configs

Safely syncs your generated tool trajectories and updated configurations to the cloud (`enigmare/v3-crawler` on Hugging Face) with SHA-256 verification so no progress is lost.

```bash
python3 backup/backup.py --only custom_tools config
```

- **Configuration**: [`backup/backup_config.json`](file:///Users/engmare/personal-projects/crawler/backup/backup_config.json)
- **Output**: Generates `backup_manifest.json` and performs chunked, resumable upload.

---

## Step 3: Stage 1 Foundation Shards (120.07B Train Tokens — Already Built)

Your 2,575 Stage 1 shards (`120.07B` train tokens: 52.2% text, 28.9% code, 19.0% math) are already built and backed up on `enigmare/v3-crawler`. On a fresh GPU server, restore them via `bash bin/restore.sh --repo enigmare/v3-crawler` instead of re-sharding. Only re-run the command below if rebuilding from scratch:

```bash
PYTHONPATH=. .venv/bin/python cli/data/curate_and_shard.py --config config/yaml/stage1/data_pipeline.yaml
```

- **Configuration**: [`config/yaml/stage1/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage1/data_pipeline.yaml)
- **Output Destination**: `data/shards/stage1/` (`corpus_manifest.json`, `sharding_state.json`)

---

## Step 4: Train Stage 1 Foundation Base Model (Nylon 1.35B)

Trains the Nylon 1.35B architecture (1.35B total / 1.08B non-embed) from scratch in the WSD Stable Phase (`decay_ratio: 0.0`, constant peak LR `3e-4`, `global_batch_size: 512`, `max_steps: 56500` = ~118.5B tokens).

### Distributed 8× H100 (Recommended):
```bash
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

### Budget-Chunked / Stop-and-Resume Run (see `BUDGET_CHUNKED_TRAINING.md`):
```bash
# Calculate steps for a dollar budget or token milestone (e.g. 10B tokens):
PYTHONPATH=. .venv/bin/python cli/pretraining/budget_calculator.py --target-tokens 10B --config config/yaml/stage1/train.yaml

# Run up to that step limit and resume later from the exact shard with --resume:
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml --max-steps 4768
```

- **Configuration**: [`config/yaml/stage1/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage1/train.yaml)
- **Checkpoints Saved To**: `checkpoints/v3_base/v3/`

---

## Step 5: Compile Stage 2 Specialist Annealing Shards (8.0B Tokens)

Curates and shards the 8.0B specialist annealing mixture across 5 isolated domain folders: **Dialogue & Instructions (35%)**, **Tool Calling (25% — custom v2 + v1 + xLAM + Glaive)**, **Reasoning & Math (15%)**, **Code Anchors (15%)**, and **Knowledge Anchors (10%)**, with SQL-dump/CSV filtering and third-party `<|eot_id|>` scrubbing.

```bash
PYTHONPATH=. .venv/bin/python cli/data/curate_and_shard.py --config config/yaml/stage2/data_pipeline.yaml
```

- **Configuration**: [`config/yaml/stage2/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/data_pipeline.yaml)
- **Output Destination**: `data/shards/stage2/` (`dialogue_instruct/`, `tool_calling/`, `reasoning_math/`, `code_anchor/`, `knowledge_anchor/`, `corpus_manifest.json`)

---

## Step 6: Verify Stage 1 Checkpoint in Stage 2 Config

Once Stage 1 finishes, verify [`config/yaml/stage2/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/train.yaml) points `resume_checkpoint` to your Stage 1 checkpoint (default: `checkpoints/v3_base/v3/latest.pt`).

---

## Step 7: Train Stage 2 Specialist Annealing (1× or 2× GPU)

Resumes training from the Stage 1 foundation weights and streams the 8.0B specialist mixture with cosine cooldown decay (`1.5e-4` → `1.0e-5`, `activation_checkpointing: true`).

### Multi-GPU (e.g. 2× GPU):
```bash
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage2/train.yaml
```

### Single GPU:
```bash
PYTHONPATH=. .venv/bin/python cli/pretraining/train.py --config config/yaml/stage2/train.yaml
```

- **Configuration**: [`config/yaml/stage2/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/train.yaml)
- **Checkpoints Saved To**: `checkpoints/v3_specialist/v3/`

---

## Step 8: Final Cloud Backup & Synchronization

Uploads the final training run logs, configuration manifests, and datasets to your Hugging Face backup repository.

```bash
python3 backup/backup.py
```

- **Verify Backup Status**:
```bash
python3 backup/backup.py --dry-run
```
