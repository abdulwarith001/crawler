# 🚀 Two-Stage Pre-training & Tool Data Execution Runbook

This runbook outlines the exact commands to run and their chronological execution order to generate custom enterprise tool data, compile binary shards, train Nylon 1.35B across Stage 1 and Stage 2, and back up artifacts to Hugging Face.

---

## Chronological Workflow Diagram

```mermaid
flowchart TD
    S1["1. Generate Tool Data\n(generate_custom_tools.py)"] --> B1["2. Backup Tools & Config\n(backup.py)"]
    B1 --> S3["3. Shard Stage 1 Corpus\n(120B tokens -> data/shards/stage1)"]
    S3 --> S4["4. Train Stage 1 Foundation\n(Nylon 1.35B -> checkpoints/v3_base)"]
    S4 --> S5["5. Shard Stage 2 Specialist Data\n(10B tokens -> data/shards/stage2)"]
    S5 --> S6["6. Set resume_checkpoint in stage2/train.yaml"]
    S6 --> S7["7. Train Stage 2 Annealing\n(Cosine Cooldown -> checkpoints/v3_specialist)"]
    S7 --> S8["8. Final Backup to Hugging Face"]
```

---

## Step 1: Generate Enterprise Custom Tool Data

Synthesizes multi-turn, multi-tool enterprise calling trajectories (parallel calls, sequential chains, error recovery, hard negatives, and clarifications) across 50 enterprise tools using the DeepSeek teacher model.

```bash
python3 cli/data/generate_custom_tools.py --concurrency 8 --append
```

- **Configuration**: [`config/yaml/custom_tool_generation.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/custom_tool_generation.yaml)
- **Output Destination**:
  - `output/custom_tools/anneal.jsonl` (70% split for Stage 2 annealing)
  - `output/custom_tools/sft.jsonl` (20% split for post-training SFT)
  - `output/custom_tools/eval.jsonl` (10% held-out benchmark)
  - `output/custom_tools/manifest.json` (Token counts and validation pass rate)

---

## Step 2: Backup Generated Tool Data & Configs

Safely syncs your generated tool trajectories and updated configurations to the cloud (`enigmare/v3-crawler` on Hugging Face) with SHA-256 verification so no progress is lost.

```bash
python3 backup/backup.py --only custom_tools config
```

- **Configuration**: [`backup/backup_config.json`](file:///Users/engmare/personal-projects/crawler/backup/backup_config.json)
- **Output**: Generates `backup_manifest.json` and performs chunked, resumable upload.

---

## Step 3: Compile Stage 1 Foundation Shards (120B Tokens)

Executes the 8-stage data curation, MinHash deduplication, benchmark decontamination, and tokenization pipeline for the broad general foundation corpus (FineWeb-Edu, Cosmopedia, The Stack code, OpenWebMath).

```bash
python3 cli/data/curate_and_shard.py --config config/yaml/stage1/data_pipeline.yaml
```

- **Configuration**: [`config/yaml/stage1/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage1/data_pipeline.yaml)
- **Output Destination**: `data/shards/stage1/` (`shard_00000.bin`, `corpus_manifest.json`)

---

## Step 4: Train Stage 1 Foundation Base Model (Nylon 1.35B)

Trains the Nylon 1.35B architecture from scratch on the 120B token corpus in the WSD Stable Phase (constant peak LR $3\times 10^{-4}$, ~57,220 optimizer steps).

### Distributed Multi-GPU (Recommended):
```bash
PYTHONPATH=. torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

### Single GPU / Workstation:
```bash
PYTHONPATH=. python3 cli/pretraining/train.py --config config/yaml/stage1/train.yaml
```

- **Configuration**: [`config/yaml/stage1/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage1/train.yaml)
- **Checkpoints Saved To**: `checkpoints/v3_base/`

---

## Step 5: Compile Stage 2 Specialist Annealing Shards (10B Tokens)

Curates and shards the specialist annealing mixture: your verified custom tool dataset from `output/custom_tools/`, high-quality verified API calls from Salesforce xLAM 60K, public function calling dialogues (Glaive FC v2), instruction datasets (Open-Orca, UltraChat), and 40% code/math/knowledge replay anchors to prevent catastrophic forgetting.

```bash
python3 cli/data/curate_and_shard.py --config config/yaml/stage2/data_pipeline.yaml
```

- **Configuration**: [`config/yaml/stage2/data_pipeline.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/data_pipeline.yaml)
- **Output Destination**: `data/shards/stage2/` (`shard_00000.bin`, `corpus_manifest.json`)

---

## Step 6: Set Stage 1 Checkpoint in Stage 2 Config

Once Stage 1 finishes training, open [`config/yaml/stage2/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/train.yaml#L13) and set `resume_checkpoint` to your generated checkpoint path.

```yaml
# In config/yaml/stage2/train.yaml (line 13):
resume_checkpoint: checkpoints/v3_base/v3/<your_stage1_checkpoint>.pt
```

*(You can choose either the final step checkpoint or the lowest validation loss checkpoint).*

---

## Step 7: Train Stage 2 Specialist Annealing

Resumes training from the Stage 1 foundation model weights and streams the 10B specialist mixture with a continuous 1-cosine learning rate cooldown decay ($1.5\times 10^{-4} \to 1.0\times 10^{-5}$).

### Distributed Multi-GPU (Recommended):
```bash
PYTHONPATH=. torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage2/train.yaml
```

### Single GPU / Workstation:
```bash
PYTHONPATH=. python3 cli/pretraining/train.py --config config/yaml/stage2/train.yaml
```

- **Configuration**: [`config/yaml/stage2/train.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/stage2/train.yaml)
- **Checkpoints Saved To**: `checkpoints/v3_specialist/`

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
