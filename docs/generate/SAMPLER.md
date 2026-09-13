# ⚙️ Autoregressive Sampler Engine (`llm/generate/sampler.py`)

The **Nylon Sampler Engine** is the low-level, high-throughput autoregressive decoding kernel powering all text generation and chat interfaces. It implements streaming token sampling with mathematically sound truncation, repetition penalties, stop-sequence detection, and memory-safe sliding-window KV management.

---

## 🏗️ Core Data Structures

### 1. `SamplerConfig`
Defines hyper-parameters, thresholds, and stop conditions:

```python
@dataclass
class SamplerConfig:
    max_new_tokens: int = 250
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_token_ids: Optional[Set[int]] = None
    stop_strings: Optional[List[str]] = None
    device: str = "cpu"
```

### 2. `GenerationResult`
Returned upon completion of the generation loop:

```python
@dataclass
class GenerationResult:
    text: str                  # Complete emitted text
    token_ids: List[int]       # List of newly generated token IDs
    finish_reason: str         # "eos", "stop_string", or "max_tokens"
    generation_time: float     # Total wall-clock time in seconds
    tokens_per_second: float   # Generation speed throughput
```

---

## 🧮 Sampling Algorithms & Mathematical Formulations

Every autoregressive step follows a deterministic, 6-stage transformation pipeline:

```
Unnormalized Logits [1, V]
          │
          ▼
1. Repetition Penalty ──► Multiplicative scale on generated tokens
          │
          ▼
2. Temperature Scaling ──► Logits / Temperature (or Greedy Argmax if <= 0)
          │
          ▼
3. Top-K Truncation ──► Mask logits below K-th highest value to -inf
          │
          ▼
4. Top-P (Nucleus) ──► Mask cumulative tail beyond mass P to -inf
          │
          ▼
5. Softmax Normalization ──► Exponentiate & normalize into categorical distribution
          │
          ▼
6. Multinomial Sampling ──► Draw token id ~ Categorical(p)
```

### 1. Multiplicative Repetition Penalty
To prevent repetitive loops and token cycling, logits for tokens previously emitted ($t \in \mathcal{T}_{\text{generated}}$) are penalized multiplicatively according to Keskar et al.:

$$\text{logit}'(t) = \begin{cases} \text{logit}(t) / \alpha & \text{if } \text{logit}(t) > 0 \\ \text{logit}(t) \cdot \alpha & \text{if } \text{logit}(t) \le 0 \end{cases}$$

where $\alpha$ is `repetition_penalty` (typically $1.1$).

### 2. Temperature Scaling & Greedy Argmax
If `temperature <= 0.0`, stochastic sampling is bypassed entirely, executing pure greedy decoding:
$$\hat{t} = \arg\max_{t} \text{logits}(t)$$

When `temperature > 0.0`, logits are scaled by temperature $T$:
$$z_i = \frac{\text{logits}_i}{T}$$

### 3. Top-$K$ Filtering
Logits outside the top $K$ values are set to $-\infty$:
$$z_i = -\infty \quad \forall i \text{ where } \text{rank}(z_i) > K$$

### 4. Top-$P$ (Nucleus) Filtering
Tokens are sorted in descending order of logits, and their cumulative softmax probabilities are computed. Tokens whose cumulative sum exceeds threshold $p$ are masked:
$$\sum_{j=1}^{m} \text{softmax}(z_{(j)}) \le p$$
All sorted tokens $j > m$ receive $z_{(j)} = -\infty$.

### 5. Categorical Sampling
Remaining unmasked tokens are converted to valid probabilities via Softmax:
$$P(t_i) = \frac{\exp(z_i)}{\sum_j \exp(z_j)}$$
The next token is sampled using `torch.multinomial(P, num_samples=1)`.

---

## 🛡️ Leakage-Proof Stop String Buffering

When streaming tokens in real time, stopping at a multi-token text string (such as `\nUser:` or `<|im_end|>`) presents a leakage challenge: the model might emit the first token of a stop string (e.g. `\n`) before the rest is generated. If immediately yielded to the terminal, the stop string partially leaks.

The Nylon Sampler solves this with a **Safe Lookahead Buffer**:

1. Calculate maximum stop string character length:
   $$L_{\text{max}} = \max_{s \in \text{stop\_strings}} \text{len}(s)$$
2. When a new token piece arrives, append it to `pending_text`.
3. Check if any stop string is present in `pending_text`:
   - If found: Emit only the characters preceding the stop string, record `finish_reason="stop_string"`, and break immediately.
4. If no stop string is matched and `len(pending_text) > L_{\text{max}}`:
   - Yield the safe prefix `pending_text[:-L_{\text{max}}]`.
   - Retain only the trailing $L_{\text{max}}$ characters in `pending_text` for the next check.
5. If generation concludes without a stop string match, flush any remaining characters in `pending_text`.

---

## 🔍 Robust EOS Token Resolution (`resolve_eos_id`)

Different tokenizer formats and serialization checkpoints store the end-of-sequence token differently. `resolve_eos_id` uses a 3-tier fallback strategy:
1. Inspects `tokenizer.vocab._token_to_id["<eos>"]` or `_special_token_to_id["<eos>"]`.
2. Attempts direct encoding: `tokenizer.encode("<eos>", allowed_special=True)`.
3. Defaults to the canonical Nylon vocab ID `3` if unspecified.

---

## 🐍 Python API Reference & Examples

### Real-Time Streaming Generation
```python
import torch
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.generate.sampler import SamplerConfig, generate_stream

# Load model and tokenizer
checkpoint = torch.load("checkpoints/best_checkpoint.pt", map_location="cpu")
model = GPTModel(checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"])
tokenizer = Tokenizer.from_directory("models/tokenizer")

prompt = "def fibonacci(n: int) -> int:"
prompt_ids = tokenizer.encode(prompt, allowed_special=True)

config = SamplerConfig(
    max_new_tokens=150,
    temperature=0.2,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.1,
    stop_strings=["\n\n\n", "def "],
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# Stream chunks as they generate
stream = generate_stream(model, tokenizer, prompt_ids, config=config)
for chunk in stream:
    print(chunk, end="", flush=True)

# Access generator outcome
result = stream.value
print(f"\n[Generated {len(result.token_ids)} tokens in {result.generation_time:.2f}s ({result.tokens_per_second:.1f} tok/s)]")
```

### Programmatic Non-Streaming Completion
```python
from llm.generate.sampler import generate_completion

result = generate_completion(model, tokenizer, prompt_ids, config=config)
print("Complete text:", result.text)
print("Finish reason:", result.finish_reason)
```
