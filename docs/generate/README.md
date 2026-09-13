# ⚡ Text Generation, Interactive Chat & Sampling Engine

Welcome to the **Nylon Text Generation and Inference Hub**. This directory provides full architectural references, operator manuals, CLI flags, and mathematical formulations for running autoregressive inference on Nylon Foundation and Post-Trained models.

---

## 🗺️ Documentation Index

| Guide | File | Focus & Description |
|:------|:-----|:--------------------|
| **[Raw Generation CLI](RUN.md)** | [`docs/generate/RUN.md`](RUN.md) | Single-prompt completions, base model interactive REPL, per-token probability diagnostics, and `generation.yaml` blueprint. |
| **[Interactive Chat CLI](CHAT.md)** | [`docs/generate/CHAT.md`](CHAT.md) | Multi-turn conversational REPL for SFT/RL/DPO checkpoints, sliding-window history pruning, `<thought>` CoT streaming, and `chat.yaml` blueprint. |
| **[Autoregressive Sampler Engine](SAMPLER.md)** | [`docs/generate/SAMPLER.md`](SAMPLER.md) | Low-level decoding engine (`llm/generate/sampler.py`): Temperature scaling, Top-$k$, Top-$p$ (nucleus), repetition penalties, safe stop-string buffering, and Python API. |

---

## 🧭 Which Interface Should I Use?

```
                          ┌──────────────────────────┐
                          │ Which checkpoint is it?  │
                          └────────────┬─────────────┘
                                       │
                ┌──────────────────────┴──────────────────────┐
                ▼                                             ▼
     ┌───────────────────────┐                     ┌───────────────────────┐
     │ Pretraining Checkpoint│                     │ Post-Trained Alignment│
     │   (Stage 1 / Stage 2) │                     │   (SFT / RL / DPO)    │
     └──────────┬────────────┘                     └──────────┬────────────┘
                │                                             │
                ▼                                             ▼
     Use: python3 -m cli.generate.run             Use: python3 -m cli.generate.chat
     ---------------------------------            ----------------------------------
     • Raw continuation / prompt fills            • Multi-turn dialogue with memory
     • Code autocompletion                        • System instructions & personas
     • No ChatML formatting overhead              • Chain-of-thought (<thought>) reasoning
     • Token probability diagnostics              • Interactive slash commands (/clear, etc.)
```

---

## 🚀 Quick Start Cheat-Sheet

### 1. Base Model Raw Generation
```bash
# Interactive completion REPL (default config/yaml/generate/generation.yaml)
PYTHONPATH=. python3 -m cli.generate.run

# One-shot programmatic prompt
PYTHONPATH=. python3 -m cli.generate.run \
    --checkpoint checkpoints/best_checkpoint.pt \
    --prompt "def merge_sort(arr):" \
    --max-new-tokens 150 \
    --temperature 0.2
```

### 2. Conversational Chat REPL
```bash
# Interactive terminal chat (default config/yaml/generate/chat.yaml)
PYTHONPATH=. python3 -m cli.generate.chat

# Multi-turn chat with explicit reasoning trace visibility
PYTHONPATH=. python3 -m cli.generate.chat \
    --checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt \
    --show-thoughts \
    --temperature 0.7
```

### 3. Python Sampling Engine
```python
from llm.generate.sampler import SamplerConfig, generate_stream, generate_completion

config = SamplerConfig(
    max_new_tokens=256,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.1,
    stop_strings=["\nUser:", "<|im_end|>"],
)

# Real-time streaming
for chunk in generate_stream(model, tokenizer, prompt_ids, config=config):
    print(chunk, end="", flush=True)
```
