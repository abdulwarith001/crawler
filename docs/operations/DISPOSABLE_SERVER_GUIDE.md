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
bash bin/restore.sh --repo enigmare/v3-crawler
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
  bash bin/restore.sh --repo enigmare/v3-crawler

  # Restore a specific commit revision or tag
  bash bin/restore.sh --repo enigmare/v3-crawler --revision a1b2c3d4
  ```

---

### Phase 3: Executing Stage 1, Stage 2 & Post-Training Pipelines

All CLI entrypoints load YAML configurations from `config/yaml/`:

| Pipeline Action | Command | Config Loaded |
| :--- | :--- | :--- |
| **Stage 1 Pre-training (8× H100)** | `PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage1/train.yaml` | `config/yaml/stage1/train.yaml` |
| **Stage 1 Budget / Token Calculator** | `PYTHONPATH=. .venv/bin/python cli/pretraining/budget_calculator.py --target-tokens 10B --config config/yaml/stage1/train.yaml` | `config/yaml/stage1/train.yaml` |
| **Stage 2 Annealing (1×/2× GPU)** | `PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu cli/pretraining/train.py --config config/yaml/stage2/train.yaml` | `config/yaml/stage2/train.yaml` |
| **Stage 3 SFT Training** | `PYTHONPATH=. .venv/bin/python cli/sft/train_sft.py --config config/yaml/sft/sft.yaml` | `config/yaml/sft/sft.yaml` |
| **Interactive Text Generation** | `PYTHONPATH=. .venv/bin/python -m cli.generate.run` | `config/yaml/generation.yaml` |
| **Interactive Chat REPL** | `PYTHONPATH=. .venv/bin/python -m cli.generate.chat` | `config/yaml/sft/sft.yaml` |
| **Benchmark Evaluation Platform** | `PYTHONPATH=. .venv/bin/python -m cli.eval.run` | `config/yaml/eval.yaml` |

*Note: You can override any YAML parameter via CLI flags (e.g. `--max-steps 4768` for a 10B-token Stage 1 chunk, or `--resume checkpoints/v3_base/v3/latest.pt` to continue from the exact shard).*

---

### Phase 3.1: Running Long Training Jobs inside `tmux` (SSH Disconnect Protection)

To ensure long-running training jobs continue uninterrupted if your SSH connection drops:

```bash
# 1. Start a new named tmux session
tmux new -s stage1_training

# 2. Launch Stage 1 (Nylon 1.35B on 8x H100) inside tmux
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu \
  cli/pretraining/train.py \
  --config config/yaml/stage1/train.yaml

# (Or stop at a 10B-token checkpoint to inspect & test, then resume with --resume:)
# PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu \
#   cli/pretraining/train.py \
#   --config config/yaml/stage1/train.yaml \
#   --max-steps 4768

# 3. Detach from tmux session (keeps running in background):
#    Press: Ctrl + B, then press D

# 4. Re-attach to session anytime:
tmux attach -t stage1_training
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
  PYTHONPATH=. .venv/bin/python backup/backup.py --repo enigmare/v3-crawler

  # Backup specific stage (e.g. only checkpoints)
  PYTHONPATH=. .venv/bin/python backup/backup.py --repo enigmare/v3-crawler --only checkpoints
  ```

---

## 🔒 Environment Variables Reference

Store your credentials in `.env` (it will **never** be backed up or committed):

```env
HF_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
HF_BACKUP_REPO=enigmare/v3-crawler
DEEPSEEK_API_KEY=sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
```
