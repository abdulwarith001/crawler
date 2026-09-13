# Stage 2: Visual Instruction Tuning & Conversational Reasoning

Stage 2 transforms the aligned vision-language model into an interactive assistant capable of multi-turn visual dialogues, document understanding, chart reasoning, and structured `<think>...</think>` problem-solving.

---

## 1. Core Intuition & The Three Tiers

Now that Stage 1 has aligned the projector to translate visual patches into language tokens, Stage 2 teaches the LLM **how to reason and converse about what it sees**.

Stage 2 implements three experimental tiers to give you full control over the trade-off between reasoning capability and catastrophic forgetting:

```
Conservative (Zero Forgetting) <───────────────────────────> Aggressive (Highest Ceiling)
         [ Tier A ]                     [ Tier B ] ⭐                       [ Tier C ]
       Projector Only                 LoRA Attention                        Full SFT
     (~10.5M trainable)             (~12.5M trainable)                 (~300M+ trainable)
```

### The Three Tiers Explained

| Tier | What is Trained? | What is Frozen? | Trainable Parameters | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Tier A** (`projector_only`) | Projector only | ViT (100%), LLM (100%) | ~10.5M | Fast baseline, zero risk of text degradation |
| **Tier B** (`lora_attention`) ⭐ | Projector + LoRA ($r=16, \alpha=32$) on Attention (`q_proj`, `v_proj`, `c_attn`) | ViT (100%), Base LLM (100%) | ~12.5M | **Production Baseline**: Attention heads adapt to visual tokens while base weights stay frozen |
| **Tier C** (`full_sft`) | Projector + Entire LLM | ViT (100%) | 100% of LLM (~300M+) | Maximum reasoning ceiling on large clusters |

---

## 2. Strict Mutual Exclusivity Rule

The YAML configuration enforces strict **mutual exclusivity**:
* **Exactly ONE tier must have `enabled: true`**. All other tiers must have `enabled: false`.
* If zero tiers or multiple tiers are enabled simultaneously, training **hard-fails immediately** before touching the GPU:
  ```
  ValueError: Configuration validation failed: Multiple tiers enabled simultaneously: ['tier_a', 'tier_b']. Exactly ONE tier must have 'enabled: true'. Training hard-failed.
  ```

---

## 3. Inputs and Outputs

* **Input Data**:
  * `output/vision/instruct/train.jsonl` (DocVQA, ChartQA, ScienceQA `<think>` traces, LLaVA conversations)
  * `output/vision/instruct/val.jsonl`
* **Input Checkpoints**:
  * `checkpoints/vision/projector_stage1.pt` (Stage 1 warm projector)
  * `checkpoints/rl/best.pt` (Base LLM checkpoint with `model_config`)
* **Output Artifact**:
  * `checkpoints/vision/instruct/instruct_tier_b.pt` (Projector + LoRA weights + full metadata)

---

## 4. YAML Configuration

File: [`config/yaml/vision/train_instruct.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/vision/train_instruct.yaml)

```yaml
# Nylon Vision: Stage 2 Instruction Tuning Configuration
# Multi-turn conversational reasoning, document comprehension, and diagram QA.

version: "1.0"

training:
  stage: 2
  epochs: 2
  batch_size: 4
  gradient_accumulation_steps: 4
  max_grad_norm: 1.0
  warmup_ratio: 0.03
  weight_decay: 0.01

data:
  train_file: "output/vision/instruct/train.jsonl"
  val_file: "output/vision/instruct/val.jsonl"
  max_seq_len: 4096

model:
  llm_checkpoint: "checkpoints/rl/best.pt"
  tokenizer_dir: "models/v3/tokenizer"

vision:
  encoder: "google/siglip-base-patch16-384"
  image_size: 384
  patch_size: 16
  num_visual_tokens: 144

tiers:
  # Tier A: Projector Only (Zero-catastrophic-forgetting baseline)
  tier_a:
    enabled: false
    name: "projector_only"
    vit_frozen: true
    llm_frozen: true
    use_lora: false
    lr_projector: 2.0e-5
    lr_llm: 0.0

  # Tier B: LoRA Adaptation (Recommended Production Baseline)
  tier_b:
    enabled: true
    name: "lora_attention"
    vit_frozen: true
    llm_frozen: true  # Base weights frozen; only LoRA matrices trained
    use_lora: true
    lora:
      rank: 16
      alpha: 32.0
      dropout: 0.05
      target_modules: ["c_attn", "q_proj", "v_proj"]
    lr_projector: 2.0e-5
    lr_lora: 2.0e-4

  # Tier C: Full Multimodal SFT (Uncapped reasoning ceiling)
  tier_c:
    enabled: false
    name: "full_sft"
    vit_frozen: true
    llm_frozen: false
    use_lora: false
    lr_projector: 2.0e-5
    lr_llm: 1.0e-5

checkpoints:
  stage1_projector_checkpoint: "checkpoints/vision/projector_stage1.pt"
  output_dir: "checkpoints/vision/instruct"
  save_every_steps: 1000
```

### Key Parameter Explanations
* `data.max_seq_len: 4096`: Extended context length to support multi-turn conversations and long reasoning traces (`<think>...</think>`).
* `tiers.tier_b.lr_projector: 2.0e-5`: A much smaller learning rate than Stage 1 (2e-5 vs 1e-3) prevents catastrophic forgetting of aligned visual embeddings.
* `tiers.tier_b.lr_lora: 2.0e-4`: LoRA matrices train with standard fine-tuning learning rate (2e-4).
* `tiers.tier_b.lora.target_modules`: Injects low-rank adapters into self-attention projection layers (`q_proj`, `v_proj`, `c_attn`).

---

## 5. Execution Commands

### Production Run (Default Active Tier from YAML):
```bash
python3 cli/vision/train_instruct.py \
  --config config/yaml/vision/train_instruct.yaml
```

### CLI Tier Override (Optional):
```bash
# Explicitly force Tier A
python3 cli/vision/train_instruct.py \
  --config config/yaml/vision/train_instruct.yaml \
  --tier tier_a

# Explicitly force Tier B
python3 cli/vision/train_instruct.py \
  --config config/yaml/vision/train_instruct.yaml \
  --tier tier_b
```

---

## 6. Checkpoint Metadata Structure

When Stage 2 completes, `instruct_tier_b.pt` is saved with full architecture and tier provenance embedded:

```python
{
    "stage": 2,
    "tier": "B",
    "tier_name": "lora_attention",
    "model_config": ModelConfig(...),            # Full LLM architecture
    "vision_config": {
        "encoder": "google/siglip-base-patch16-384",
        "image_size": 384,
        "patch_size": 16,
        "num_visual_tokens": 144,
        "grid_size": 24,
        "spatial_merge_size": 2,
    },
    "training_config": {
        "stage": 2,
        "tier": "tier_b",
        "epochs": 2,
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
        "max_grad_norm": 1.0,
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "lr_projector": 2e-5,
        "lr_lora": 2e-4,
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "lora_dropout": 0.05,
        "target_modules": ["c_attn", "q_proj", "v_proj"],
        "save_every_steps": 1000,
    },
    "data_config": {
        "train_file": "output/vision/instruct/train.jsonl",
        "val_file": "output/vision/instruct/val.jsonl",
        "max_seq_len": 4096,
    },
    "projector_state_dict": OrderedDict(...),
    "lora_state_dict": OrderedDict(...),         # Trained LoRA delta matrices
    "trainable_params": 12489856,
}
```

This checkpoint serves directly as the reference policy ($\pi_{\text{ref}}$) for Stage 3 Multimodal DPO.
