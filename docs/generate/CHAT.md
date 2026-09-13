# 💬 Conversational Chat CLI (`cli.generate.chat`)

`cli.generate.chat` is a full-featured terminal chat REPL engineered for post-trained conversational models (Stage 3 SFT, Stage 4 VRRL/GRPO, and Stage 5 DPO). It manages conversation state, formats prompts according to the Nylon ChatML specification, dynamically prunes context history, and optionally streams internal reasoning traces (`<thought>...</thought>`).

---

## 🎯 Supported Checkpoint Stages

`cli.generate.chat` automatically discovers model hyper-parameters and architecture presets from the checkpoint metadata:
- **Stage 3 SFT**: Supervised fine-tuned instruction models (`checkpoints/sft/best_checkpoint.pt`).
- **Stage 4 RL**: Verifiable reasoning models with chain-of-thought traces (`checkpoints/rl/best_checkpoint_rl.pt`).
- **Stage 5 DPO**: Direct preference aligned models (`checkpoints/dpo/best_checkpoint_medium_dpo.pt`).

---

## 🏗️ Prompt Template Architecture

The chat interface formats multi-turn dialogue into the canonical Nylon ChatML template using [`llm.sft.formatting.SFTFormatter`](../../llm/sft/formatting.py):

```
<|im_start|>system
You are Nylon, a helpful, precise, and honest AI coding and reasoning assistant.<|im_end|>
<|im_start|>user
How do I implement binary search in Python?<|im_end|>
<|im_start|>assistant
<thought>
The user wants a clean binary search implementation.
I should provide an iterative function with clear boundary checks and O(log n) time complexity.
</thought>
Here is an efficient, iterative binary search in Python:
...<|im_end|>
<|im_start|>user
Can you explain the mid calculation?<|im_end|>
<|im_start|>assistant
```

### Stop Sequence Safeguards
To prevent the model from hallucinating subsequent user or system turns, the chat REPL injects the following stop sequences into the sampler:
- Canonical `<eos>` token ID
- `<|im_end|>` special token string
- `\nUser:` and `\n<|im_start|>user`
- `\nSystem:` and `\n<|im_start|>system`

---

## 🧠 Chain-of-Thought (<thought>) Trace Streaming

For reasoning and RL-aligned checkpoints, the model frequently generates thinking traces before formulating its final response.

```
You: Why is quicksort generally preferred over mergesort for arrays?

Nylon:
  [Thinking Process]
  Analyzing internal properties:
  - Cache locality: Quicksort exhibits sequential memory access in inner loops.
  - Space complexity: O(log n) auxiliary stack space vs O(n) for mergesort arrays.
  - Constant factor overhead is significantly lower.

Quicksort is typically preferred for contiguous in-memory arrays for two primary reasons:
1. Cache Locality: The inner partitioning loop accesses contiguous memory sequentially...
```

### Toggling Thought Visibility
- **Display Reasoning (`--show-thoughts`)**: Streams the `<thought>` block in a dimmed, styled terminal banner before the final answer.
- **Conceal Reasoning (`--hide-thoughts`)**: Transparently suppresses the `<thought>` section, streaming only the final assistant response to stdout.

---

## 🔄 Dynamic Context Pruning

As conversations progress across multiple turns, dialogue length eventually approaches the model's maximum sequence length (e.g., 2048 or 4096 tokens).

The chat REPL employs `prune_history_to_context`:
1. The **System Instruction** turn is **strictly pinned** at index 0 to preserve persona and behavior guidelines.
2. The **Latest User Turn** is **strictly preserved** so the assistant always has the current prompt.
3. Intermediate historical turns are pruned in pairs (oldest User + Assistant turns first) until total prompt tokens fit comfortably within the allowable budget (`context_length - max_new_tokens - margin`).

---

---

## 🖼️ Dual Mode: Pure Text & Multimodal Vision

The Nylon chat interface provides seamless dual-mode conversational execution:

1. **Pure Text Mode (Default)**:
   - When no image is specified (`image: null` or omitted), the chat REPL operates as a standard text-only conversational assistant.
   - **Zero Vision Overhead**: The SigLIP vision encoder, image preprocessor, and projector are completely lazy-loaded; they consume zero memory and compute until an image is loaded.
2. **Multimodal Vision Mode**:
   - Supplying an image via `--image <path>` or in-session `/image <path>` automatically initializes the vision pipeline.
   - Images are downsampled via $2\times 2$ spatial merging into **144 visual tokens** and spliced directly into continuous context embeddings.
   - Typing `/text` unloads the active image and reverts instantly to pure language mode.

### LoRA Adapter Auto-Fusion
When running checkpoints from **Stage 2 Visual Instruct (Tier B)** or **Stage 3 MM-DPO**, the chat CLI automatically detects `lora_state_dict`, instantiates low-rank adapters, and fuses them into base model weights (`merge_lora_weights`) on startup for zero-overhead inference.

---

## ⌨️ Interactive In-Session Commands

While interacting with the chat REPL, dynamic commands allow runtime state modification without restarting the model:

| Command | Action | Description |
|:--------|:-------|:------------|
| `/image <path>` | Load / Swap Image | Encodes the target image and caches 144 visual tokens into the conversation. |
| `/text` | Pure Text Mode | Unloads the active image and reverts session to pure language conversation. |
| `/clear` | Reset Dialogue | Clears turn history buffer while retaining the system prompt persona. |
| `/info` | Runtime Telemetry | Displays active image status, cached visual token counts, and token budget. |
| `/tokens` | Token Budget | Calculates and displays current token consumption across active turns. |
| `/temp <val>` | Dynamic Temperature | Updates sampling temperature on-the-fly (e.g., `/temp 0.3`). |
| `/exit` or `/quit` | Terminate Session | Exits the chat REPL cleanly. |

---

## ⚙️ CLI Parameter Reference

| Flag | Short | Default | Description |
|:-----|:------|:--------|:------------|
| `--config` | `-cfg` | `config/yaml/generate/chat.yaml` | Path to chat YAML configuration file. |
| `--checkpoint` | `-c` | `None` (auto-loaded from config) | Path to trained model checkpoint (`.pt`). |
| `--tokenizer` | `-t` | `models/v3/tokenizer` | Path to tokenizer directory. |
| `--preset` | `-p` | `None` (auto-detected from checkpoint) | Model preset architecture name. |
| `--system-prompt` | `-s` | Standard Nylon persona | Custom system prompt persona string. |
| `--image` | `-i` | `None` | Optional initial image path for multimodal visual reasoning. |
| `--projector-checkpoint` | | `None` | Path to trained projector weights (auto-extracted if unified). |
| `--max-new-tokens` | `-n` | `512` | Maximum generation tokens per assistant turn. |
| `--temperature` | | `0.7` | Sampling temperature for conversational variety. |
| `--top-p` | | `0.9` | Nucleus sampling probability cutoff. |
| `--top-k` | | `50` | Top-$k$ vocabulary filter. |
| `--repetition-penalty`| | `1.1` | Repetition penalty to discourage echoing and loops. |
| `--show-thoughts` | | `True` | Visually displays `<thought>` reasoning blocks. |
| `--hide-thoughts` | | `False` | Hides `<thought>` reasoning traces from the terminal. |
| `--device` | | `auto` | Execution device (`auto`, `cuda`, `mps`, `cpu`). |

---

## 📋 YAML Configuration Blueprint

The default runtime configuration is defined in [`config/yaml/generate/chat.yaml`](../../config/yaml/generate/chat.yaml):

```yaml
# config/yaml/generate/chat.yaml
# ─── 1. Model & Tokenizer Paths ───────────────────────────────────────────────
checkpoint: checkpoints/dpo/best_checkpoint_medium_dpo.pt   # Aligned model checkpoint (.pt)
tokenizer: models/v3/tokenizer                                  # Trained canonical Tokenizer

# ─── 2. Conversational Sampling Hyperparameters ───────────────────────────────
max_new_tokens: 512          # Maximum generation budget per assistant turn
temperature: 0.7             # Conversational temperature (0.7 balanced for dialogue)
top_k: 50                    # Top-K candidate vocabulary filter
top_p: 0.9                   # Top-P nucleus sampling probability mass
repetition_penalty: 1.1      # Repetition penalty multiplier
stream: true                 # Stream tokens live to terminal stdout

# ─── 3. Persona & Reasoning Display ───────────────────────────────────────────
system_prompt: "You are Nylon (Nylon V1), an AI assistant created by Abdulwarith..."
show_thoughts: true          # Visually format internal reasoning traces (<thought>...</thought>)

# ─── 4. Hardware & Seed ───────────────────────────────────────────────────────
device: auto                 # Execution device: 'auto', 'cuda', 'mps', 'cpu'
seed: 42                     # Deterministic random seed

# ─── 5. Multimodal Vision (Optional) ──────────────────────────────────────────
image: null                  # Optional initial image path (null = pure text mode)
projector_checkpoint: null   # Optional standalone projector checkpoint (or auto-loaded from checkpoint)
```
