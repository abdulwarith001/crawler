# 🧶 Nylon Vision: Multimodal Vision-Language Model Stack

Nylon Vision extends the Nylon language model into an aligned, production-grade multimodal Vision-Language Model (VLM) capable of dense optical character recognition, document layout comprehension, complex chart analysis, diagram deduction, and grounded multi-turn conversation.

---

## 📚 Documentation Index

Every stage of the vision pipeline is documented in detail in its own dedicated guide:

| Step | Document | Purpose & Key Topics |
| :---: | :--- | :--- |
| **0** | [**Data Preparation Guide**](file:///Users/engmare/personal-projects/crawler/docs/vision/DATA_PREPARATION.md) | Ingestion of 5-pillar VQA alignment data, instruction tuning pairs, and MM-DPO preference triples. |
| **1** | [**Stage 1: Projector Warmup**](file:///Users/engmare/personal-projects/crawler/docs/vision/STAGE1_PROJECTOR.md) | Representation alignment training the 10.5M parameter 2-layer MLP projector while keeping encoder and LLM frozen. |
| **2** | [**Stage 2: Visual Instruction Tuning**](file:///Users/engmare/personal-projects/crawler/docs/vision/STAGE2_INSTRUCTION.md) | Multi-turn reasoning with Tier B LoRA attention adaptation and balanced `<think>...</think>` deliberate reasoning traces. |
| **3** | [**Stage 3: MM-DPO Alignment**](file:///Users/engmare/personal-projects/crawler/docs/vision/STAGE3_DPO.md) | Direct Preference Optimization on chosen vs. rejected pairs to eliminate object hallucination and fix numerical errors. |
| **4** | [**Stage 4: Evaluation & Chat**](file:///Users/engmare/personal-projects/crawler/docs/vision/STAGE4_EVAL_AND_CHAT.md) | Disaggregated evaluation on 6 benchmarks (POPE, ChartQA, DocVQA, OCRBench, etc.) and interactive terminal chat REPL. |

---

## 🎯 Architecture Specifications

```
                              NYLON MULTIMODAL ARCHITECTURE
                              
  Image (384x384 RGB)
          │
          ▼
  ┌────────────────────────┐
  │ SigLIP-Base ViT (16x16)│  576 patches (24x24), D_vis = 768  [FROZEN]
  └────────────────────────┘
          │
          ▼
  ┌────────────────────────┐
  │ 2x2 Spatial Compression│  Concatenates 4 adjacent patches: (576, 768) -> (144, 3072)
  └────────────────────────┘
          │
          ▼
  ┌────────────────────────┐
  │ Multimodal Projector   │  2-layer MLP: Linear(3072, 2048) -> GELU -> Linear(2048, 2048)
  │ (10.5M Parameters)     │  Trained across Stages 1, 2, and 3
  └────────────────────────┘
          │
          ▼ (144 Visual Tokens)
  ┌────────────────────────┐
  │ Sequence Splicer       │  Replaces <image> token in text stream with 144 visual embeddings
  └────────────────────────┘
          │
          ▼ (Continuous Sequence Spliced Embeddings)
  ┌────────────────────────┐
  │ Nylon GPT Model        │  Decoder Transformer (2048-dim, RoPE, RMSNorm, SwiGLU)
  │ (Aligned via SFT + RL) │  Stage 1: Frozen | Stage 2: LoRA Q,K,V | Stage 3: DPO LoRA
  └────────────────────────┘
          │
          ▼
  Grounded Multimodal Output (Direct Answer or <think>...</think> Reasoning)
```

### Core Architecture Parameters

* **Input Resolution**: $384 \times 384$ pixels (bicubic interpolation, normalized to $[-1, 1]$).
* **Vision Backbone**: `google/siglip-base-patch16-384` ($24 \times 24 = 576$ patches, feature dimension 768).
* **Spatial Merge**: Row-major $2 \times 2$ pixel-shuffle downsampling:
  $$576 \text{ patches} \xrightarrow{2 \times 2 \text{ compression}} 144 \text{ visual tokens} \quad (144 \times 3072)$$
* **Context Budget**: 144 tokens consume only **$3.52\%$** of Nylon's 4,096 context window, leaving **3,952 tokens** for conversational history and multi-step reasoning.
* **Multimodal Projector**: 2-layer MLP (`Linear(3072, 2048) -> GELU -> Linear(2048, 2048)`) totaling exactly **$10,489,856$ parameters (~10.5M)**.
* **Sequence Integration**: Continuous embedding sequence splicing bypassing discrete codebooks while strictly preserving Rotary Position Embeddings (RoPE).

---

## 🔄 Checkpoint Lineage & Dataflow

```
Stage 0: Ingestion
  Dataset Sources ──► cli/vision/prepare_data.py
                         ├── output/vision/alignment/train.jsonl
                         ├── output/vision/instruct/train.jsonl
                         └── output/vision/dpo/train.jsonl
                                │
Stage 1: Projector Warmup       │
  checkpoints/rl/best.pt ───────┼──► cli/vision/train_projector.py
                                │       │
                                │       ▼
                                │    checkpoints/vision/projector/best_projector.pt
                                │       │
Stage 2: Instruction Tuning     │       │
                                └───┬───┘
                                    ▼
                             cli/vision/train_instruct.py (Tier B LoRA)
                                    │
                                    ▼
                             checkpoints/vision/instruct/instruct_tier_b.pt
                                    │
Stage 3: MM-DPO Alignment           │
                                    ▼
                             cli/vision/train_dpo.py
                                    │
                                    ▼
                             checkpoints/vision/dpo/dpo_final.pt
                                    │
Stage 4: Serving & Eval             ├──────────────────────────┐
                                    ▼                          ▼
                         cli/vision/evaluate.py      cli/generate/chat.py
                         (6 Benchmark Suites)        (Interactive Multimodal REPL)
```

---

## ⚡ Hardware & Execution Guidelines

### Production Training (Remote GPU Cluster)
Real training runs require CUDA accelerators with sufficient VRAM:
* **Stage 1 (Projector)**: Single 24GB GPU (e.g. RTX 4090 / A10G) or 1x A100.
* **Stage 2 (Tier B LoRA)**: Single 24GB GPU or 1x A100 40GB/80GB.
* **Stage 3 (MM-DPO)**: 1x to 2x A100 80GB (due to parallel policy and reference forward passes).

### Local Machine Verification (Zero Network / Offline)
To test the pipeline locally on resource-constrained development machines (such as macOS):
1. Use `--preset tiny` or `--preset small`.
2. Set `max_samples: 2` or `max_steps: 2`.
3. Unit tests use `VisionEncoderWrapper(pretrained=False)`, enabling instant, 100% offline verification without downloading SigLIP weights (~814MB) or filling disk space:
   ```bash
   PYTHONPATH=. ./.venv/bin/pytest tests/vision -v
   ```
   *(41/41 unit tests passing)*

---

## 📁 Repository Map

```
crawler/
├── cli/vision/
│   ├── prepare_data.py       # Data validation and preparation script
│   ├── train_projector.py    # Stage 1: Projector representation alignment
│   ├── train_instruct.py     # Stage 2: Visual instruction tuning (Tiers A, B, C)
│   ├── train_dpo.py          # Stage 3: Multimodal Direct Preference Optimization
│   └── evaluate.py           # Stage 4: 6-benchmark automated evaluation harness
├── cli/generate/
│   └── chat.py               # Multimodal interactive terminal chat REPL
├── config/yaml/vision/
│   ├── train_projector.yaml  # Stage 1 hyperparameters & data paths
│   ├── train_instruct.yaml   # Stage 2 hyperparameters & tier definitions
│   └── train_dpo.yaml        # Stage 3 hyperparameters & DPO loss settings
├── docs/vision/
│   ├── README.md             # Master overview and table of contents (this file)
│   ├── DATA_PREPARATION.md   # Step 0: Ingestion & 5-pillar VQA formatting
│   ├── STAGE1_PROJECTOR.md   # Step 1: Projector training guide
│   ├── STAGE2_INSTRUCTION.md # Step 2: Visual instruction tuning guide
│   ├── STAGE3_DPO.md         # Step 3: Multimodal DPO alignment guide
│   └── STAGE4_EVAL_AND_CHAT.md# Step 4: Benchmark evaluation & chat guide
├── llm/vision/
│   ├── dataset.py            # Multimodal datasets, collators & image preprocessing
│   ├── encoder.py            # SigLIP vision encoder wrapper (online & offline modes)
│   ├── loss.py               # Stage-specific loss functions (InfoNCE, SFT, DPO)
│   ├── projector.py          # 2-layer MLP projector with 2x2 spatial compression
│   └── splicer.py            # Continuous multimodal sequence splicing engine
└── tests/vision/             # 41 comprehensive unit & integration tests
```
