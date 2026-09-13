# 🖥️ Raw Text Generation & Completion CLI (`cli.generate.run`)

`cli.generate.run` provides raw, autoregressive token generation for foundation and pretrained Nylon models. It evaluates input prompts directly against next-token logits without injecting conversational scaffolding or chat templates.

---

## 🎯 When to Use `cli.generate.run`

- **Foundation Model Probing**: Evaluating continuation quality of raw Stage 1 (Foundation) or Stage 2 (Specialist Annealing) pretraining checkpoints.
- **Code Completion**: Completing function signatures, class implementations, and docstrings.
- **Document Continuation**: Autoregressively finishing essays, technical specifications, and structured documents.
- **Logit Diagnostics**: Inspecting token-by-token entropy and top-$k$ probability distributions to analyze model confidence or repetition issues.

---

## 🚀 Execution Modes

### 1. Interactive Prompt REPL (Default)
When invoked without a `--prompt` argument, the CLI launches an interactive prompt loop:
```bash
PYTHONPATH=. python3 -m cli.generate.run
```
Type any text prompt, press Enter, and watch the tokens stream live to the terminal. Press `Ctrl+C` or `Ctrl+D` (or enter `exit` / `quit`) to terminate.

### 2. Single-Prompt Completion (One-Shot)
To execute a deterministic continuation and return immediately to the shell:
```bash
PYTHONPATH=. python3 -m cli.generate.run \
    --checkpoint checkpoints/best_checkpoint.pt \
    --tokenizer models/tokenizer \
    --prompt "def binary_search(arr, target):" \
    --max-new-tokens 150 \
    --temperature 0.2 \
    --top-p 0.9
```

### 3. Logit Diagnostics Mode (`--diagnostics`)
Enables live per-token probability inspection:
```bash
PYTHONPATH=. python3 -m cli.generate.run \
    --checkpoint checkpoints/best_checkpoint.pt \
    --prompt "The capital of France is" \
    --diagnostics
```
In diagnostics mode, every generated token displays:
- Chosen token string and token ID
- Model confidence (probability of chosen token)
- Top 3 alternative candidate tokens with their softmax probabilities
- Step entropy (measuring generation uncertainty)

---

## ⚙️ CLI Parameter Reference

| Flag | Short | Default | Description |
|:-----|:------|:--------|:------------|
| `--config` | `-cfg` | `config/yaml/generate/generation.yaml` | Path to generation YAML blueprint. |
| `--checkpoint` | `-c` | `None` (auto-detects from config) | Path to PyTorch model checkpoint (`.pt`). |
| `--tokenizer` | `-t` | `models/tokenizer` | Path to trained BPE Tokenizer directory. |
| `--preset` | `-p` | `None` (reads from checkpoint metadata) | Architecture preset (`small`, `medium`, `large`). |
| `--prompt` | | `None` | Prompt string (if omitted, launches interactive REPL). |
| `--max-new-tokens` | `-n` | `150` | Maximum new tokens to sample. |
| `--temperature` | | `0.2` | Sampling temperature. `0.0` triggers deterministic argmax. |
| `--top-k` | | `50` | Top-$k$ vocabulary truncation threshold. |
| `--top-p` | | `0.9` | Top-$p$ cumulative probability mass filter (nucleus). |
| `--repetition-penalty`| | `1.1` | Multiplicative penalty applied to previously generated token logits. |
| `--stream` / `--no-stream` | | `True` | Live terminal token streaming. |
| `--diagnostics` | | `False` | Enables per-step top-logit diagnostic reporting. |
| `--device` | | `auto` | Target device (`auto`, `cuda`, `mps`, `cpu`). |
| `--seed` | | `42` | Random seed for reproducible generation. |

---

## 📋 YAML Configuration Blueprint

By default, `cli.generate.run` reads parameters from [`config/yaml/generate/generation.yaml`](../../config/yaml/generate/generation.yaml). Any command-line argument overrides its corresponding YAML key:

```yaml
# config/yaml/generate/generation.yaml
model:
  checkpoint: "checkpoints/best_checkpoint.pt"
  tokenizer: "models/tokenizer"
  preset: "medium"

sampling:
  max_new_tokens: 150
  temperature: 0.2
  top_k: 50
  top_p: 0.9
  repetition_penalty: 1.1

runtime:
  device: "auto"
  stream: true
  seed: 42
  diagnostics: false
```

---

## 💡 Practical Examples

### Greedy Deterministic Code Completion
When generating code, deterministic sampling prevents syntax hallucinations and favors exact algorithmic patterns:
```bash
PYTHONPATH=. python3 -m cli.generate.run \
    --prompt "class LRUCache:\n    def __init__(self, capacity: int):\n" \
    --temperature 0.0 \
    --max-new-tokens 200
```

### Creative Ideation & Writing
Higher temperature with nucleus sampling allows diversified completions without degenerating into low-probability noise:
```bash
PYTHONPATH=. python3 -m cli.generate.run \
    --prompt "The exploration vessel entered orbit around Kepler-186f." \
    --temperature 0.8 \
    --top-k 40 \
    --top-p 0.92 \
    --max-new-tokens 300
```
