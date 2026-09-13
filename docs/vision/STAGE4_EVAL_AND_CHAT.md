# Stage 4: Benchmark Evaluation & Interactive Multimodal Chat

Stage 4 covers the post-training lifecycle of the Nylon Vision model: rigorous zero-shot / few-shot multimodal benchmark evaluation and real-time interactive terminal chat with live image reasoning.

---

## 1. Automated Benchmark Evaluation Harness

The benchmark evaluation harness evaluates checkpoints across 6 standard visual reasoning suites without requiring third-party cloud APIs.

Entrypoint: [`cli/vision/evaluate.py`](file:///Users/engmare/personal-projects/crawler/cli/vision/evaluate.py)

```
                            BENCHMARK EVALUATION HARNESS
                            
    Input Image ───► [SigLIP ViT] ──► [Projector (2x2)] ──► 144 Visual Tokens
                                                                   │
                                                                   ▼
    Prompt Text ───► [Tokenizer]  ────────────────────────► Text Embeddings
                                                                   │
                                                                   ▼
                                                       [Multimodal Splicer]
                                                                   │
                                                                   ▼
                                                         [Nylon GPT Decoder]
                                                                   │
                                                                   ▼
                                                            Greedy Decoding
                                                                   │
                                                                   ▼
                                                          Scoring & Metric Engine
                                                      (EM, Relaxed-Acc, POPE F1)
```

### Supported Benchmarks & Task Types

| Benchmark | Focus / Task Type | Metric Used | Why It Matters |
| :--- | :--- | :--- | :--- |
| **POPE** | Object Hallucination Probe | Precision, Recall, F1, Yes-Ratio | Measures whether model invents non-existent objects |
| **ChartQA** | Bar, line, and pie charts | Relaxed Accuracy (5% tolerance) + EM | Tests mathematical & coordinate axis reading |
| **DocVQA** | Forms, receipts, and invoices | Exact Match (normalized) + ANLS | Tests dense layout comprehension & OCR |
| **OCRBench** | Scene text, handwriting, symbols | Exact Match | Evaluates dense optical character recognition |
| **TextVQA** | Natural scene text queries | VQA Accuracy | Tests OCR embedded within natural environments |
| **MMMU** | College-level multi-discipline STEM | Multiple-Choice / Exact Match | Measures complex multimodal reasoning |

---

## 2. Evaluation Metrics Formulation

### 1. Relaxed Numeric Accuracy (ChartQA & Numeric QA)
Predictions are normalized and checked for relaxed percentage tolerance $\tau = 0.05$ ($5\%$ tolerance):

$$\text{RelaxedMatch}(y, \hat{y}) = \begin{cases} 1 & \text{if } \text{norm}(y) = \text{norm}(\hat{y}) \\ 1 & \text{if } \frac{|\text{val}(y) - \text{val}(\hat{y})|}{\max(|\text{val}(y)|, 10^{-8})} \le 0.05 \\ 0 & \text{otherwise} \end{cases}$$

### 2. POPE Object Hallucination Probe Metrics
Measures True Positives ($TP$), False Positives ($FP$), and False Negatives ($FN$) for object existence queries:

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

The **Yes-Ratio** ($\frac{\text{Count}(\text{"yes"})}{N_{\text{total}}}$) detects binary affirmation bias, ensuring the model is not simply answering "yes" to every question.

---

## 3. Running Benchmark Evaluation (Held-Out `test.jsonl`)

The evaluation harness evaluates models against the dedicated held-out test manifest created in Stage 0 (`output/vision/instruct/test.jsonl`).

> [!IMPORTANT]
> **Strict Zero-Fallback Policy**:
> - Mock datasets and dummy tokenizers are strictly forbidden in production evaluation.
> - An explicit `--checkpoint` path is mandatory.
> - Projector weights must be provided via `--projector-checkpoint` or extracted directly from a unified checkpoint (`projector_state_dict`).
> - Missing test manifests, missing tokenizers, or missing image files immediately raise explicit `FileNotFoundError` exceptions.

### YAML Configuration

File: [`config/yaml/vision/evaluate.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/vision/evaluate.yaml)

```yaml
version: "1.0"

data:
  test_file: "output/vision/instruct/test.jsonl"

model:
  checkpoint: "checkpoints/vision/instruct/instruct_tier_b.pt"
  projector_checkpoint: "checkpoints/vision/instruct/instruct_tier_b.pt"
  tokenizer_dir: "models/v3/tokenizer"

vision:
  encoder: "google/siglip-base-patch16-384"
  image_size: 384
  patch_size: 16
  num_visual_tokens: 144

evaluation:
  max_new_tokens: 64
  batch_size: 1
  output_json: "reports/vision_benchmark_results.json"
  device: "auto"
```

### CLI Execution

```bash
# Evaluate using default YAML configuration
PYTHONPATH=. python3 cli/vision/evaluate.py

# Evaluate a specific checkpoint on a custom test manifest
PYTHONPATH=. python3 cli/vision/evaluate.py \
  --checkpoint checkpoints/vision/dpo/dpo_final.pt \
  --test-file output/vision/instruct/test.jsonl \
  --tokenizer-dir models/v3/tokenizer \
  --output-json reports/dpo_test_results.json
```

### Generated Report Format
The output JSON file (`reports/vision_benchmark_results.json`) contains structured metric breakdowns:

```json
{
  "pope": {
    "accuracy": 88.5,
    "precision": 90.2,
    "recall": 86.4,
    "f1": 88.25,
    "yes_ratio": 49.1,
    "total_evaluated": 500
  },
  "chartqa": {
    "relaxed_accuracy": 64.2,
    "exact_match": 58.1,
    "total_evaluated": 500
  },
  "docvqa": {
    "relaxed_accuracy": 71.0,
    "exact_match": 69.5,
    "total_evaluated": 500
  }
}
```

---

## 4. Interactive Multimodal Chat REPL

Nylon provides a zero-latency terminal chat REPL supporting continuous multimodal conversation with live image swapping and reasoning trace visualization.

> [!NOTE]
> **Dual-Mode Operation & Pure Text Compatibility**:
> Chat functions identically as a standard language model assistant when no image is provided (`image: null` in YAML or omitted in CLI). The SigLIP vision encoder and projector are completely lazy-loaded; they consume zero memory or compute until an image is explicitly loaded.

### Starting Multimodal Chat

```bash
# Launch chat with an initial image and trained checkpoints
PYTHONPATH=. python3 cli/generate/chat.py \
  --checkpoint checkpoints/vision/instruct/instruct_tier_b.pt \
  --projector-checkpoint checkpoints/vision/instruct/instruct_tier_b.pt \
  --image assets/sample_chart.png \
  --show-thoughts
```

### In-Chat REPL Commands

While interacting in the terminal session, dynamic commands allow runtime state modification without restarting the model:

| Command | Action | Description |
| :--- | :--- | :--- |
| `/image <path>` | Load / Swap Image | Processes the specified image through SigLIP + Projector and caches the 144 visual tokens |
| `/text` | Unload Image | Reverts session to pure language conversation mode |
| `/clear` | Reset Buffer | Clears conversation history buffer and re-initializes the system prompt |
| `/info` | Model Status | Displays active checkpoint, context length, active image path, and visual token count |
| `exit` / `quit` | Terminate Session | Cleanly exits the chat REPL |

### Example Chat Session

```text
======================================================================
         🧶 Nylon V1 Interactive Chat REPL (Multimodal Enabled)     
======================================================================
Checkpoint    : checkpoints/vision/instruct/instruct_tier_b.pt
Context Limit : 4096 tokens
Active Image  : assets/annual_revenue_breakdown.png
Thoughts View : Visible (🧠)
System Persona: You are Nylon, an AI assistant created by Abdulwarith...
Commands      : '/image <path>' to load image, '/clear' to reset dialogue,
                '/text' to unload image, '/info' for status, 'exit' to quit

User: Which segment had the highest growth between 2023 and 2024?

Assistant: 
🧠 Thinking:
1. Locate the horizontal axis for years: 2023 and 2024.
2. Identify segments: Cloud Services (blue), Hardware (green), Licensing (orange).
3. In 2023, Cloud was $42M; in 2024, Cloud reached $68M (+61.9%).
4. Hardware grew from $30M to $32M (+6.7%). Licensing was flat at $15M.
5. Cloud Services demonstrates the highest relative and absolute growth.
---
Based on the bar chart, **Cloud Services** experienced the highest growth, expanding from $42M in 2023 to $68M in 2024 (a ~62% increase).

User: /image receipts/grocery_sept_2024.jpg
Image loaded: receipts/grocery_sept_2024.jpg (144 visual tokens cached)

User: What was the total amount paid and what payment method was used?

Assistant:
🧠 Thinking:
1. Scanning receipt text from top to bottom.
2. Bottom summary lines: Subtotal $54.20, Tax $4.34, Total $58.54.
3. Tender line below total: 'VISA ending in 4821'.
---
The total amount paid was **$58.54**, charged to a **Visa card** (ending in 4821).
```

---

## 5. Deliberate Reasoning & Streaming Architecture

1. **Continuous Embedding Splicing**:
   - The image is encoded into visual tokens: $\mathbf{V} \in \mathbb{R}^{1 \times 144 \times d_{\text{model}}}$.
   - Prompt tokens are embedded into: $\mathbf{E}_{\text{text}} \in \mathbb{R}^{1 \times L_{\text{text}} \times d_{\text{model}}}$.
   - Spliced into continuous sequence: $[\mathbf{E}_{\text{prefix}}, \mathbf{V}, \mathbf{E}_{\text{suffix}}]$.
   - Visual tokens are preserved across multi-turn exchanges in the turn context without re-encoding.

2. **Thought Stream Filter**:
   - When `--show-thoughts` is enabled, internal `<think>...</think>` tokens stream with distinct terminal formatting (dimmed text / emoji prefix).
   - When `--hide-thoughts` is used, reasoning tokens are evaluated in the KV-cache to maintain reasoning quality, but hidden from the user terminal, outputting only the final grounded answer.

---

## 6. Checkpoint Self-Containment

All checkpoints saved by Stages 1, 2, and 3 (`train_projector.py`, `train_instruct.py`, `train_dpo.py`) embed self-contained configurations:

```python
checkpoint = {
    "projector_state_dict": projector.state_dict(),
    "lora_state_dict": lora_weights,              # (Stage 2 & 3)
    "model_config": model_config.to_dict(),        # LLM dimensions, heads, layers
    "vision_config": {
        "encoder": "google/siglip-base-patch16-384",
        "image_size": 384,
        "patch_size": 16,
        "num_visual_tokens": 144,
        "vision_dim": 768,
        "llm_dim": 2048,
        "use_spatial_merge": True,
    },
    "training_config": training_hyperparameters,
    "metadata": {
        "stage": 3,
        "completed_at": "2026-09-13T...",
    }
}
```

This guarantees that `chat.py` and `evaluate.py` automatically infer the correct architecture dimensions without configuration drift or manual CLI flags.
