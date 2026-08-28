# 🚀 Nylon V1 Deployment & Export Guide

> **Author:** Abdulwarith  
> **Model Repository:** [`enigmare/nylon-v1`](https://huggingface.co/enigmare/nylon-v1)  
> **Target Run-times:** Hugging Face Hub, Transformers, GGUF (llama.cpp), Ollama CLI & Desktop App

---

## 📋 Overview of Export Architecture

The Nylon export pipeline translates custom PyTorch checkpoints (`GPTModel`) into canonical, production-ready formats across the modern LLM ecosystem.

```mermaid
graph TD
    A["Nylon Checkpoint (.pt)"] --> B["cli.deploy.export_hf"]
    B --> C["Hugging Face Transformers Directory<br/>(SafeTensors, Tokenizer, Config)"]
    C --> D["Mandatory Reload & Generation Self-Test"]
    D --> E["cli.deploy.export_gguf"]
    E --> F["Official llama.cpp GGUF Export (FP16/Q4)"]
    F --> G["Automatic Modelfile Generation (System Prompt + Stop Tokens)"]
    G --> H["Upload to Hugging Face Hub (enigmare/nylon-v1)"]
    H --> I["Global 1-Command Ollama Run<br/>(ollama run hf.co/enigmare/nylon-v1)"]
```

---

## 🛠️ 1. Exporting to Hugging Face Hub (`export_hf.py`)

The Hugging Face exporter loads the custom checkpoint, validates layer shapes against `GPT2LMHeadModel`, and serializes the model using official `model.save_pretrained()` and `tokenizer.save_pretrained()`.

### Command:
```bash
python3 -m cli.deploy.export_hf \
    --checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt \
    --tokenizer models/v2/tokenizer \
    --output-dir output/deploy/nylon-v1
```

### Key Technical Details:
- **Canonical Vocabulary**: Synchronizes `vocab_size` (32,776) across tokenizer, embeddings, and `config.json`.
- **Strict Weight Translation**: Maps all 293 state dict tensors (wte, wpe, ln_f, lm_head, and 24 transformer blocks).
- **SFT Turn Formatting**: Embeds the native `System: ... \n\nUser: ... \n\nAssistant:` conversation template.
- **Automated Self-Test**: Reloads the exported folder from disk and executes sample inference before completion.

---

## 🦙 2. Exporting to GGUF & Uploading (`export_gguf.py`)

The GGUF exporter uses official `llama.cpp` (`convert_hf_to_gguf.py`) to produce high-performance GGUF binaries and automatically pushes them to the Hugging Face Hub.

### Command:
```bash
python3 -m cli.deploy.export_gguf \
    --model-dir output/deploy/nylon-v1 \
    --outfile output/deploy/nylon-v1/nylon-v1.gguf \
    --upload \
    --repo enigmare/nylon-v1
```

### Key Technical Details:
- **Zero Assertion Hacks**: Uses official `llama.cpp` conversion.
- **Embedded BPE Merges**: Preserves all 32,508 BPE merges in the GGUF header.
- **Automated Modelfile Creation**: Generates and uploads the companion `Modelfile` with stop tokens (`<eos>`, `User:`, `System:`) and temperature parameters directly to the Hugging Face repo.

---

## 💬 3. Running with Ollama (Local & GUI)

Because the GGUF and `Modelfile` are live on Hugging Face, anyone can run the model directly with a single command:

### Terminal CLI:
```bash
ollama run hf.co/enigmare/nylon-v1
```

### Ollama Desktop App (Mac / Windows):
1. Launch the **Ollama Desktop App**.
2. Select **`hf.co/enigmare/nylon-v1`** from the model dropdown.
3. Start chatting!

---

## 📦 4. Backing Up Artifacts

To archive the complete training lifecycle (checkpoints, RL data, runs, SFT datasets, and deployment GGUFs):

```bash
python3 backup/backup.py \
    --repo enigmare/crawler-backup \
    --only deploy alignment_data checkpoints models runs rl_data config evaluations training_history \
    --private
```
