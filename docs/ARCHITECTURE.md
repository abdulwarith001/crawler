# 🏗️ AI Training & Model Architecture (V3)

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                         DATA & TOKENIZATION SUBSYSTEM                       │
└─────────────────────────────────────────────────────────────────────────────┘
  Multi-Domain Sources (StackOverflow, Wiki, GitHub, Masakhane, Math, CC)
        │
        ▼
  8-Stage Curation Engine (llm/data_pipeline/)
    ├── 1. NFKC Normalizer (Preserves African diacritics & indentation)
    ├── 2. Quality Filter (Python AST validation & LaTeX sanity check)
    ├── 3. Exact SHA-256 Deduplication
    ├── 4. MinHash LSH Near-Deduplication (Jaccard threshold ≥ 0.85)
    ├── 5. 13-Gram Benchmark Decontamination (HumanEval, MBPP, GSM8K)
    ├── 6. Parallel Tokenization (65,536-vocab ProductionPretokenizer)
    ├── 7. 50M-Token Binary Sharding (shard_00000.bin ... shard_NNNNN.bin)
    └── 8. Manifest Accounting (corpus_manifest.json)

                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      PRE-TRAINING MODEL ARCHITECTURE                        │
└─────────────────────────────────────────────────────────────────────────────┘
  Prescaling & Embeddings:
    ├── Token Embedding (Vocab = 65,536, Native uint16)
    └── RoPE (Rotary Position Embeddings, Base θ = 1,000,000, No Pos Tables)

  Transformer Backbone (32 to 36 Layers):
    ├── Pre-Norm: GPTRMSNorm (Zero-mean, bias-free, eps = 1e-5)
    ├── Self-Attention: Grouped-Query Attention (GQA 4:1 to 7:1) + SDPA FlashAttention
    ├── FeedForward: SwiGLU 3-Projection Gate (SiLU(xW_gate) * xW_up) W_down
    └── Activation Checkpointing: Selective transformer block wrapping

  Optimization & Regularization:
    ├── Loss: Next-Token Cross-Entropy + Z-Loss Logit Drift Regularization (1e-4)
    ├── Scheduler: Warmup-Stable-Decay (WSD with 1-Cosine decay)
    └── Distributed: PyTorch FSDP (ZeRO-3 Full Shard) + Torchrun DDP

                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     POST-TRAINING REASONING & RLVR                          │
└─────────────────────────────────────────────────────────────────────────────┘
  Stage 2: Supervised Fine-Tuning (SFT)
    └── Long-CoT Reasoning Format: <think> ... </think> <solution> ... </solution>

  Stage 3: Reinforcement Learning with Verifiable Rewards (RLVR)
    ├── Policy Optimizer: Value-Free Group Relative Policy Optimization (GRPO)
    └── Verifier Sandbox: Safe isolated subprocess test executor for Coding & Math
```

---

## 🏛️ Model Architecture Presets

| Preset | Total Parameters | Layers ($L$) | Embed Dim ($d$) | Heads ($h_q$) | KV Heads ($h_{kv}$) | MLP Dim ($d_{\text{mlp}}$) | Context |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`500m`** | **~474M** | 24 | 1024 | 16 | 4 (4:1 GQA) | 3584 | 4096 |
| **`1b`** | **~1.05B** | 28 | 1536 | 16 | 4 (4:1 GQA) | 5376 | 4096 |
| **`3b`** | **~3.05B** | 36 | 2560 | 32 | 8 (4:1 GQA) | 7680 | 4096 |
| **`5b`** | **~5.03B** | 32 | 3584 | 28 | 4 (7:1 GQA) | 10,240 | 4096 |

---

## ⚡ Core Technical Invariants

1. **65,536 Vocabulary with Single-Digit Splitting**:
   - Arithmetic tokens (`\d`) are never merged into multi-digit numbers, eliminating arithmetic hallucinations.
   - Preserves African Unicode diacritics (`ẹ, ọ, ṣ, ɓ, ɗ, ƙ`).
   - Indentation runs (2, 4, 8 spaces) encoded as atomic tokens for code compression.
2. **RoPE Frequency ($\theta = 1{,}000{,}000$)**:
   - Enables long-context generalization out to 32k/64k tokens without positional decay.
3. **Grouped-Query Attention (GQA)**:
   - Compresses Key-Value cache memory footprint by 75%–85% during inference.
4. **WSD Learning Rate Schedule**:
   - Linear Warmup $\rightarrow$ Constant Stable phase $\rightarrow$ Rapid Cosine Decay in the final 10–15% of compute. Allows checkpoint branch experimentation during the stable plateau without retraining.
5. **Auxiliary Z-Loss Regularization**:
   - Penalizes $\log^2(\sum e^z)$ to prevent extreme logit drift in BF16/FP16 training.
