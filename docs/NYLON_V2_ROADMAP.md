# 🧶 Nylon V2: Next-Generation Scaling & Intelligence Roadmap

> **Author:** Abdulwarith  
> **Target Architecture:** Modern LLaMA / Mistral Decoder (1.5B – 3B Parameters)  
> **Key Goal:** Leap from 338M experimental baseline to high-reasoning, accurate local LLM running seamlessly on Hugging Face & Ollama.

---

## 📊 1. Retrospective & Learnings from Nylon V1 (338M)

| Dimension | Nylon V1 (Current) | Nylon V2 (Target) | Why This Matters |
| :--- | :--- | :--- | :--- |
| **Architecture** | GPT-2 (2019 standard) | Modern LLaMA / Mistral (2024+) | RoPE, SwiGLU, and RMSNorm drastically improve gradient flow and training efficiency. |
| **Parameter Scale** | 338 Million ($d=1024, L=24$) | **1.5 Billion – 3 Billion** ($d=2048, L=28$) | 1.5B–3B is the golden ratio for consumer laptops: fast inference on Mac/CPU, with high reasoning capacity. |
| **Attention Mechanism** | Multi-Head Attention (MHA) | Grouped-Query Attention (GQA, 8 KV heads) | Reduces KV cache memory by 75%, allowing longer contexts (4K–8K) without OOM. |
| **Positional Encoding** | Absolute Learned Position Embeddings | Rotary Position Embeddings (RoPE) | Better length extrapolation, zero sequence degradation at context boundaries. |
| **SFT / Alignment** | Basic Multi-Turn SFT + DPO | Multi-Stage Curated SFT + Verifiable RL (GRPO) | Math & coding verification ensures factual accuracy rather than loose hallucinations. |
| **Deployment Engine** | Custom Exporter $\to$ HF $\to$ GGUF | Native Transformers + Official `llama.cpp` pipeline | Instant 1-click publishing to Hugging Face and Ollama with verified tokenizers. |

---

## 🗺️ 2. Step-by-Step Nylon V2 Roadmap

```mermaid
graph TD
    A[Phase 1: Modern Architecture Upgrade] --> B[Phase 2: High-Density Pre-Training Corpus]
    B --> C[Phase 3: Pre-Training at 1.5B Scale]
    C --> D[Phase 4: High-Precision SFT & Persona Tuning]
    D --> E[Phase 5: Verifiable RL / GRPO for Code & Math]
    E --> F[Phase 6: Multi-Format Quantization & Deployment]
```

---

### 🧱 Phase 1: Architecture Modernization (LLaMA-3 / Mistral Backbone)

Upgrade model implementation in `llm/` to modern open-weights standards:

1. **RMSNorm instead of LayerNorm**:
   $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   - Faster computation, zero mean-centering overhead, superior numerical stability in FP16/BF16.
2. **SwiGLU Activation**:
   $$\text{SwiGLU}(x) = (\text{Swish}(xW_{\text{gate}})) \odot (xW_{\text{up}}) W_{\text{down}}$$
   - Replaces standard GELU with gated linear units, yielding higher expressive capacity per parameter.
3. **Grouped-Query Attention (GQA)**:
   - $16$ Query heads, $4$ or $8$ Key/Value heads.
   - Drastically accelerates inference throughput in Ollama while cutting memory consumption.
4. **Rotary Position Embeddings (RoPE)**:
   - Eliminates static learned position tables, enabling native context expansion up to 4,096 or 8,192 tokens.

---

### 📚 Phase 2: High-Density Pre-Training Data Curation

Quality of pre-training tokens determines the factual ceiling of the model.

1. **Synthesized High-Quality Code & Reasoning (40%)**:
   - Python, TypeScript, Rust, Go, SQL, Bash with docstrings, comments, and typed signatures.
2. **Textbooks, Systems & Technical Papers (30%)**:
   - Computer architecture, algorithms, distributed systems, mathematics, and science.
3. **Curated Clean Web (Fineweb-Edu / Cosmopedia) (30%)**:
   - Filtered for high educational score, eliminating conversational noise and low-information text.
4. **Target Pre-Training Budget**:
   - ~50 Billion to 100 Billion high-density tokens for 1.5B parameters (Chinchilla-optimal range).

---

### 🏋️ Phase 3: Distributed Pre-Training Engine

1. **Precision**: `bfloat16` / `FlashAttention-2` enabled natively.
2. **Learning Rate Schedule**: Cosine annealing with Warmup to 5e-4, decaying to 5e-5.
3. **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay $0.1$, gradient clipping $1.0$).
4. **Checkpointing**: Automated loss tracking, validation perplexity monitoring, and wandb logging.

---

### 🎯 Phase 4: SFT Alignment & Strict Persona Grounding

1. **Strict Conversational Format**:
   - Adopt standard **ChatML** (`<|im_start|>` / `<|im_end|>`) or LLaMA-3 header format natively inside tokenizer from day 1.
2. **Curated Instruction Sets (50,000 – 100,000 samples)**:
   - Strict identity attribution: *"You are Nylon V2, an AI engineering and reasoning model created by Abdulwarith."*
   - Code reasoning, step-by-step math, systems design, and concise terminal command generation.
3. **Loss Masking**:
   - Compute gradient loss **only on the Assistant's response tokens**, masking User and System prompt tokens.

---

### 🧪 Phase 5: Verifiable RL (GRPO / Unit-Test Rewards)

Utilize the existing [`llm/rl`](file:///Users/engmare/personal-projects/crawler/llm/rl/trainer/trainer.py) infrastructure already present in this repo:

1. **Code Execution Sandbox Verifier**:
   - Model generates Python code $\to$ Run tests in isolated sandbox $\to$ Reward = $+1.0$ if all unit tests pass, $-1.0$ if runtime error or failed test.
2. **Math & Logic Exact Match Verifier**:
   - Model generates chain-of-thought $\to$ Parse final boxed answer $\to$ Binary reward for exact numeric equality.
3. **Outcome**:
   - Forces the model to eliminate hallucinated syntax and output only verified, working code.

---

### 🚀 Phase 6: Automated 1-Click Deployment (Hugging Face & Ollama)

Using the newly established canonical export pipeline:

1. **Hugging Face Hub**:
   - Direct `save_pretrained()` with native BF16 SafeTensors.
   - Comprehensive model card, benchmark evaluation scores, and live web chat widget.
2. **GGUF Multi-Quantization**:
   - Produce **`Q4_K_M`** (optimized for low RAM laptops), **`Q8_0`** (near-lossless), and **`FP16`** binaries.
3. **Ollama Hub Registry**:
   - Publish to official Ollama library: `ollama run enigmare/nylon-v2`.

---

## 📅 Milestones & Timeline

```
Week 1: Modern LLaMA Architecture & FlashAttention-2 Implementation in llm/
Week 2: Data Pipeline Scaling & Tokenizer Refinement (32K Vocab, ChatML Native)
Week 3: Pre-Training Run (1.5B Parameters on Cloud GPU Cluster)
Week 4: Curated SFT Instruction Tuning & Persona Attribution
Week 5: Verifiable RL / GRPO for Code & Math Correctness
Week 6: Quantization (Q4_K_M, Q8_0), Ollama Hub Push & Public Release
```
