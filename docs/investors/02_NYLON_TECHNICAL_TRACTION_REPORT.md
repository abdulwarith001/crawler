# 🔬 Nylon AI: Technical Traction & Architecture Report
## *From 339M Baseline Proof to 1.35B Frontier Pretraining*

**Abdulwahab Abdulwarith**  
*Founder & Systems Architect, Nylon AI · Enigmare Research*  
`https://www.enigmare.xyz` • `https://huggingface.co/enigmare`

---

## Executive Summary

This report provides a rigorous, data-driven overview of the technical foundations, shipped artifacts, and active pretraining roadmap for **Nylon AI**. 

Unlike conventional AI startups that build on top of high-level abstractions (such as Hugging Face Trainer or Megatron-LM), Nylon is an end-to-end language model stack built **from first principles**. Every critical layer—from multi-threaded web crawlers and AST-aware data extractors to hardware-aligned BPE tokenizers, custom PyTorch DDP training engines, sandboxed reinforcement learning verifiers, and streaming inference kernels—has been designed, implemented, and verified in-house.

### Key Milestones at a Glance:
* **V1 Model Deployed & Verified**: 339M-parameter foundation model trained on 5.09 Billion high-density tokens, fully aligned via SFT and DPO, public on Hugging Face ([`enigmare/nylon-v1`](https://huggingface.co/enigmare/nylon-v1)).
* **Massive Clean Datasets Assembled**: Over 669 GB of curated, versioned data artifacts hosted on Hugging Face ([`enigmare/v2-crawler`](https://huggingface.co/datasets/enigmare/v2-crawler) @ 412 GB and [`enigmare/v3-crawler`](https://huggingface.co/datasets/enigmare/v3-crawler) @ 257 GB).
* **Hardware-Aligned Tokenizer Breakthrough**: Published *Technical Report No. 01* documenting a 65,536-vocab BPE engine with native `uint16` binary sharding—halving token storage from 4 to 2 bytes/token, saving 240 GB across 120B tokens, and doubling OS page-cache memory density.
* **1.06B / 1.35B Foundation Pretraining Staged**: Complete data curation pipeline (120B tokens), Warmup-Stable-Decay (WSD) schedule, and Stage 2 Specialist Annealing pipeline (7.43B tokens) are 100% written, configured, and benchmarked.

---

## 1. What We Have Built & Shipped: The Nylon V1 Baseline (339M)

Before committing large compute capital to multi-billion-token runs, Nylon executed an end-to-end baseline proof to validate the full software and mathematical stack:

```
                                  THE NYLON V1 LIFECYCLE
┌──────────────────────┐      ┌──────────────────────┐      ┌──────────────────────┐
│  Phase 1: Pretrain   │ ───► │   Phase 2: SFT       │ ───► │   Phase 3: DPO       │
│  5.09B Tokens (DDP)  │      │  Multi-Turn Dialogue │      │  Length-Normed DPO   │
│  24 Layers, d=1024   │      │  Strict Persona      │      │  Concise & Fact-Held │
└──────────────────────┘      └──────────────────────┘      └──────────────────────┘
```

### Architectural & Training Specifications
* **Parameter Volume**: 339,000,000 parameters ($L=24$ layers, $d_{\text{model}}=1024$, $h=16$ attention heads, context window $T_{\text{ctx}}=2048$).
* **Corpus Scale**: 5.09 Billion high-density tokens spanning systems code, algorithms, mathematics, and technical prose.
* **Distributed Training Engine**: Multi-GPU PyTorch Distributed Data Parallel (DDP) engine running with Brain Float 16 (`bf16`) and `torch.compile()` graph fusion.
* **Zero-RAM Duplication Dataloader**: Memory-mapped binary shards (`train.bin`, `validation.bin`) accessed via `np.memmap`. All parallel GPU workers stream directly from the unified Linux page cache without host RAM duplication.
* **Strict Divisibility & Invariant Accounting**: Guarantees identical optimization dynamics across 1, 2, 4, or 8 GPUs through automatic gradient accumulation step calculation:
  $$\text{Accumulation Steps } (G) = \frac{\text{Global Batch Size}}{\text{Local Batch Size} \times \text{GPU Count}}$$

### Post-Training & Alignment Stack
1. **Curated Multi-Turn SFT**: Supervised fine-tuning with document-isolated causal attention masks, training the model to adopt strict developer persona attribution, command generation, and multi-turn technical dialogue.
2. **Length-Normalized DPO**: Direct Preference Optimization incorporating length-penalty normalization, preventing the verbosity and sycophancy bias common in RLHF fine-tuned models.
3. **Public Deployment**: Checkpoints, Safetensors, and GGUF quantization weights published to Hugging Face at [`enigmare/nylon-v1`](https://huggingface.co/enigmare/nylon-v1).
4. **414-Test Regression Suite**: Extensive automated test suite validating causal attention masking, nucleus sampling filters, gradient backpropagation, numerical stability, and serialization integrity.

---

## 2. Proprietary Data & Tokenization Breakthroughs

Model capability is bounded by token representation efficiency and data cleanliness. Nylon developed two core infrastructural assets:

### A. The Nylon-Tokenizer (*Technical Report No. 01*)
Full technical report published at [`https://enigmare.xyz/technical-reports`](https://enigmare.xyz/technical-reports).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    NYLON-TOKENIZER ARCHITECTURAL ADVANTAGES                 │
├──────────────────────────┬──────────────────────────┬───────────────────────┤
│ Feature                  │ Industry Standard        │ Nylon-Tokenizer       │
├──────────────────────────┼──────────────────────────┼───────────────────────┤
│ Vocabulary Size ($V$)    │ 32k or 128k (Arbitrary)  │ Exact $2^{16}=65,536$ │
│ Memory-Mapped Data Type  │ `uint32` (4 bytes/token) │ `uint16` (2 bytes)    │
│ 120B Dataset Storage     │ 480.0 GB Flat Binary     │ 240.0 GB (50% Saved!) │
│ Indentation Runs         │ 1 token per 2-4 spaces   │ Greedy 8, 4, 2 spaces │
│ Arithmetic Digits        │ Multi-digit merges       │ Atomic $\backslash d$ │
│ African Language NFC     │ Severe fragmentation     │ Preserved orthography │
└──────────────────────────┴──────────────────────────┴───────────────────────┘
```

1. **Hardware-Aligned Storage (Native `uint16`)**: By sizing the vocabulary strictly to $2^{16} = 65,536$, token IDs fit exactly inside 16-bit unsigned integers. This cuts storage requirements in half ($2\text{ bytes/token}$ vs $4\text{ bytes/token}$ for `uint32`), saving **240 GB of disk storage** on our 120B dataset and **doubling the token density** resident in operating system RAM buffers during multi-GPU pretraining.
2. **Domain-Aware Code Compression**: Greedy longest-match indentation encoding (compressing 8, 4, and 2 spaces into single tokens) yields up to **8.0x compression on code whitespace**, preserving context length for complex programming logic.
3. **Atomic Digit Isolation**: Enforces explicit single-digit token boundaries, preventing random multi-digit subword merges and drastically improving arithmetic calculation accuracy.
4. **Blazing Fast Induction**: Custom inverted index-based pair frequency tracking completed all 65,266 merges across 501.2 MB of text in **52.79 seconds** on a standard Apple M1 processor.

### B. Scaled Data Ingestion Datasets (Hugging Face)
* **`enigmare/v2-crawler` (412 GB, 311 commits)**: Contains full raw extractions, checkpoints, MinHash hashes, and pre-tokenized binary files from our initial data crawl.
* **`enigmare/v3-crawler` (257 GB, 79 commits)**: Versioned production data repository housing structured code, academic math, and pedagogical textbooks for our upcoming foundation run.

---

## 3. The Current Target: Nylon 1.06B / 1.35B Foundation Model

With the baseline architecture proven and the data infrastructure scaled, we have engineered the production configurations for our flagship **1.06B – 1.35B parameter foundation model**.

### Architectural Specification (`preset: 1b`)
* **Layer Depth ($L$)**: 24 Transformer Layers
* **Hidden Dimension ($d_{\text{model}}$)**: 2048
* **Attention Mechanism**: Grouped-Query Attention (GQA) with $h_{\text{query}}=16$ and $h_{\text{kv}}=4$
  - Cuts KV-cache memory consumption by **75%**, allowing 4,096-token context windows on edge devices with minimal RAM footprint.
* **Feed-Forward Dimension ($d_{\text{mlp}}$)**: 5632 with **SwiGLU** activation.
* **Normalization**: RMSNorm with auxiliary logit $z$-loss regularization ($1.0 \times 10^{-4}$) to prevent logit drift during prolonged mixed-precision BF16 execution.
* **Context Window**: 4,096 tokens native.

---

## 4. Curated 120-Billion-Token Pretraining Corpus Composition

Nylon adheres strictly to a zero-compromise data quality policy: **never pad datasets with low-quality web dumps**. The 120B-token corpus is distributed into 2,400 binary shards (50M tokens each) across six balanced pools:

```
                      120-BILLION-TOKEN CORPUS MIXTURE
┌─────────────────────────────────────────────────────────────────────────────┐
│ 📚 Knowledge Pool (29.17% / 35.0B Tokens)                                   │
│    • FineWeb-Edu (Educational score >= 4.0): ~20.0B tokens                  │
│    • Cosmopedia-v2 (Synthetic structured textbooks): ~15.0B tokens          │
├─────────────────────────────────────────────────────────────────────────────┤
│ 💻 Polyglot Code & Schemas (29.17% / 35.0B Tokens)                         │
│    • The Stack Dedup (Python: 12B, TypeScript: 8B, JS: 5B, SQL: 5B)         │
│    • Structured JSON / YAML / AST schemas: ~5.0B tokens                     │
├─────────────────────────────────────────────────────────────────────────────┤
│ 📐 Algorithmic & Mathematical Logic (16.67% / 20.0B Tokens)                 │
│    • AutoMathText ArXiv research papers & proofs: ~12.0B tokens             │
│    • NuminaMath Chain-of-Thought reasoning: ~5.0B tokens                    │
│    • AutoMath Python symbolic math code: ~3.0B tokens                       │
├─────────────────────────────────────────────────────────────────────────────┤
│ 💬 Conversational Dialogue Foundation (16.66% / 20.0B Tokens)              │
│    • High-entropy conversational prose & filtered Q&A: 20.0B tokens         │
├─────────────────────────────────────────────────────────────────────────────┤
│ 📖 Technical Reference & Markdown Specs (8.33% / 10.0B Tokens)              │
│    • Repository Markdown, API specs, and Wikipedia: 10.0B tokens            │
└─────────────────────────────────────────────────────────────────────────────┘
```

* **Decontamination**: Automated 13-gram decontamination filters across HumanEval, MBPP, and GSM8K to ensure zero train/test benchmark leakage.
* **MinHash Deduplication**: Exact 128-permutation MinHash LSH at an 0.85 Jaccard similarity threshold.

---

## 5. Two-Stage Pretraining Protocol & Annealing

Rather than a simple one-pass cosine decay, Nylon employs a two-stage training strategy:

```
Stage 1: Foundation Pretraining (120B Tokens)
├── Schedule: Warmup-Stable-Decay (WSD)
├── Peak LR: 3.0e-4 across stable phase
└── Decay: 15% 1-cosine cooldown at end of 120B tokens
        │
        ▼
Stage 2: Specialist Domain Annealing (7.43B Tokens)
├── Fresh Optimizer State & Learning Rate: 1.5e-4 -> 1.0e-5
├── High-Density Injection: Tool-calling schemas, step-by-step proofs
└── Mathematical & Code Replay Anchors
```

### Stage 2 Specialist Annealing (`config/yaml/stage2/train.yaml`)
Immediately following base pretraining, the model undergoes a 7.43-billion-token specialist annealing phase:
* **Tool-Calling Integration**: Enforces `<|tool_call|>` and `<|tool_response|>` schema syntax directly into base weights.
* **Reasoning Anchor Replay**: Dense injection of LaTeX proofs, NuminaMath CoT, and typed software architecture specs to freeze core reasoning competence before post-training.

---

## 6. Verifiable Reasoning Post-Training Stack (GRPO)

Following pretraining, Nylon deploys a ground-truth post-training platform:

```
┌──────────────────────┐      ┌──────────────────────┐      ┌──────────────────────┐
│  Multi-Pillar SFT    │ ───► │  Verifiable GRPO RL  │ ───► │  Length-Normed DPO   │
│  Instruction Tuning  │      │  Sandboxed Execution │      │  Concise & Fact-Held │
└──────────────────────┘      └──────────────────────┘      └──────────────────────┘
```

1. **Sandboxed Code Execution Rewards**: Rather than relying on subjective human raters, the model generates candidate Python solutions evaluated inside isolated execution sandboxes. Working solutions passing all unit tests receive $+1.0$; syntax failures and runtime exceptions receive $-1.0$.
2. **Deterministic Mathematical Verification**: Symbolic math queries are evaluated against exact numeric equality verifiers.
3. **Outcome**: Elimination of syntactic hallucination, producing reliable, production-ready code outputs.

---

## 7. Honest Readiness & Execution Assessment

In early-stage AI, transparency regarding execution status is essential:

| Layer / Subsystem | Current Status | Validation Evidence |
| :--- | :---: | :--- |
| **Data Crawling & Extraction** | **100% Complete** | 669 GB hosted on Hugging Face (`v2-crawler`, `v3-crawler`). |
| **Tokenizer Engine** | **100% Complete** | Peer-grade Technical Report No. 01; $V=65,536$ native `uint16`. |
| **V1 Baseline Model (339M)** | **100% Complete** | Trained, aligned, and published on Hugging Face (`nylon-v1`). |
| **Distributed Training Infra** | **100% Complete** | PyTorch DDP engine with zero-RAM duplication and 414 test suite. |
| **1.35B Pretraining Configs** | **100% Complete** | `config/yaml/stage1/` and `stage2/` fully authored and tested. |
| **1.35B Pretraining Run** | **Staged / Ready** | **Awaiting compute cluster provisioning (8x H100 SXM nodes).** |

### The Compute Catalyst
All software systems, tokenized shard structures, hyperparameters, and evaluation harnesses are built and verified. The single remaining requirement to produce the Nylon 1.35B foundation checkpoint is the allocation of GPU compute hours.

---

## Conclusion

Nylon AI has eliminated the technical risk of language model development through systematic, first-principles engineering. We have demonstrated full-lifecycle capability with Nylon V1 and engineered an institutional-grade platform ready to execute at the 1.35B scale.

We invite technical and strategic investment partners to review our code, inspect our Hugging Face repositories, and partner with us on the upcoming foundation pretraining run.
