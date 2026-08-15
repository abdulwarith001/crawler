# 🚀 Disposable Server Infrastructure & Workflow Guide

This guide details how to spin up a fresh, disposable GPU server, initialize the environment, restore previous training state & datasets, execute training/SFT pipelines, and back up all artifacts to Hugging Face reliably.

---

## 📋 Quick Runbook (New Server Setup in 3 Commands)

When you SSH into a fresh Linux or macOS GPU server, execute these commands in order:

```bash
# 1. Clone your project repository (if not already present)
git clone https://github.com/your-username/crawler.git
cd crawler

# 2. Bootstrap the environment (Installs system build deps, Node.js, npm, package.json, Python 3.10+, PyTorch CUDA, .venv, pip packages)
bash bin/bootstrap.sh

# 3. Verify machine readiness (Checks GPU VRAM, free disk space, permissions, PyTorch acceleration)
bash bin/doctor.sh

# 4. Restore datasets, tokenizers, checkpoints & configs from Hugging Face
bash bin/restore.sh --repo username/crawler-backup
```

---

## 🛠️ Step-by-Step Workflow & Script Reference

### Phase 1: Server Initialization & Verification

#### Step 1: Environment Bootstrap (`bin/bootstrap.sh`)
* **When to run**: Immediately after setting up or connecting to a fresh server.
* **What it does**:
  - Detects operating system (Linux / macOS) and GPU hardware (CUDA / MPS).
  - Installs system packages (`build-essential`, `git`, `curl`).
  - Creates the `.venv` virtual environment.
  - Installs exact locked Python packages from `requirements.txt`.
  - Confirms PyTorch CUDA availability and verifies project module imports (`import llm`).
* **Command**:
  ```bash
  bash bin/bootstrap.sh
  ```

#### Step 2: Health Doctor (`bin/doctor.sh`)
* **When to run**: Right after bootstrap and before launching any heavy training.
* **What it does**:
  - Verifies Python version (3.10+).
  - Inspects GPU VRAM (e.g. NVIDIA A100 / RTX 4090 / Apple MPS).
  - Checks free disk space (warns if <10 GB).
  - Verifies write permissions for `checkpoints/`, `data/`, `models/`, `evaluations/`, `training/`.
  - Performs sanity import checks for `torch`, `yaml`, `huggingface_hub`, and `llm`.
* **Command**:
  ```bash
  bash bin/doctor.sh
  ```

---

### Phase 2: Restoring Artifacts (`bin/restore.sh` / `backup/restore.py`)

* **When to run**: Before training when you want to restore previous checkpoints, tokenizers, prepared datasets, or configuration files from your Hugging Face backup.
* **What it does**:
  - Downloads artifacts from your private/public Hugging Face dataset repo using `snapshot_download`.
  - Supports restoring specific git commit SHAs or tags (`--revision`).
  - **Checksum Verification**: Verifies SHA-256 hashes of all downloaded files against `backup_manifest.json`.
  - **Compatibility Check**: Confirms tokenizer vocabulary size and PyTorch state dicts.
* **Commands**:
  ```bash
  # Restore latest snapshot
  bash bin/restore.sh --repo username/crawler-backup

  # Restore a specific commit revision or tag
  bash bin/restore.sh --repo username/crawler-backup --revision a1b2c3d4
  ```

---

### Phase 3: Executing Stage 1 & Stage 2 Pipeline

All CLI entrypoints automatically load zero-argument YAML configurations from `config/yaml/`:

| Pipeline Action | Command | Default Config Loaded |
| :--- | :--- | :--- |
| **Stage 1 Pre-training** | `PYTHONPATH=. python3 cli/train.py` | `config/yaml/train.yaml` |
| **Stage 2 Dataset Prep (TS)** | `npm run export:sft` | `src/cli/exportSftDataset.ts` |
| **Stage 2 SFT Tensor Encoder** | `PYTHONPATH=. python3 cli/sft/encode_sft_corpus.py` | `config/yaml/sft.yaml` |
| **Stage 2 SFT Training** | `PYTHONPATH=. python3 cli/sft/train_sft.py` | `config/yaml/sft.yaml` |
| **SFT Visual Inspector** | `PYTHONPATH=. python3 cli/sft/inspect_sft_sample.py` | `tests/fixtures/sft_tiny.jsonl` |
| **Interactive Text Generation** | `PYTHONPATH=. python3 cli/generate.py` | `config/yaml/generation.yaml` |
| **Stage 2 SFT Chat REPL** | `PYTHONPATH=. python3 cli/sft/chat.py` | `config/yaml/sft.yaml` |
| **Benchmark Evaluation** | `PYTHONPATH=. python3 cli/sft/evaluate_sft.py` | `config/yaml/eval.yaml` |

*Note: You can override any default parameter via CLI flags (e.g. `python3 cli/train.py --batch-size 8 --learning-rate 5e-5`).*

---

### Phase 3.1: Running Long Training Jobs inside `tmux` (SSH Disconnect Protection)

To ensure long-running training jobs continue uninterrupted if your SSH connection drops:

```bash
# 1. Start a new named tmux session
tmux new -s sft_training

# 2. Run your training command inside the tmux session
PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py \
    --checkpoint checkpoints/v1_calibrated/checkpoint_medium_final.pt \
    --dataset data/sft/sft_train.json \
    --val-dataset data/sft/sft_val.json \
    --preset medium \
    --epochs 1 \
    --learning-rate 2e-5 \                      
    --version v1_sft

# 3. Detach from tmux session (keeps running in background):
#    Press: Ctrl + B, then press D

# 4. Re-attach to session anytime:
tmux attach -t sft_training
```

---

### Phase 4: Reliable Resumable Backup (`backup/backup.py`)

* **When to run**: Periodically during training, after SFT completion, or before destroying/stopping a server.
* **What it does**:
  - Scans enabled output directories (`checkpoints/`, `models/`, `data/`, `output/`, `config/`, `evaluations/`, `training/`).
  - **Strict Secret Filtering**: Automatically blocks `.env`, API keys, HF tokens, SSH keys (`id_rsa`), and `.pem` certificates.
  - **SHA-256 Checksums**: Computes exact file hashes and generates `backup_manifest.json`.
  - **Resumable Chunked Multipart Upload Engine**: Built specifically for slow network connections and huge multi-GB files (`.bin`, `.pt`). If a network connection drops mid-way, running the backup command again resumes **without re-uploading already transferred chunks**!
  - **Exponential Backoff**: Retries failed requests up to 5 times automatically.
* **Commands**:
  ```bash
  # Test backup locally without uploading (Dry-Run)
  PYTHONPATH=. python3 backup/backup.py --dry-run

  # Upload full backup to Hugging Face
  PYTHONPATH=. python3 backup/backup.py --repo username/crawler-backup

  # Backup specific stage (e.g. only checkpoints)
  PYTHONPATH=. python3 backup/backup.py --repo username/crawler-backup --only checkpoints
  ```

---

## 🔒 Environment Variables Reference

Store your credentials in `.env` (it will **never** be backed up or committed):

```env
HF_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
HF_BACKUP_REPO=username/crawler-backup
```
