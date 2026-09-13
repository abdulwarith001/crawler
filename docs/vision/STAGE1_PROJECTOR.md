# Stage 1: Multimodal Projector Warmup (Alignment)

Stage 1 is the initial multimodal alignment phase. Its sole purpose is to train the **Multimodal Projector** (~10.5M parameters) to translate visual patch features from the Vision Encoder into the Nylon language model's embedding space.

---

## 1. Core Intuition & Architecture

```
+-----------------------------------------------------------------------------------+
|                                STAGE 1 ARCHITECTURE                               |
|                                                                                   |
|  [ Image (384x384) ]                                                              |
|          │                                                                        |
|          ▼                                                                        |
|  ┌────────────────────────┐                                                       |
|  │  SigLIP Vision Encoder │ 100% FROZEN (~86M params)                             |
|  │  (google/siglip-base)  │                                                       |
|  └────────────────────────┘                                                       |
|          │                                                                        |
|          ▼ (576 patches x 768 dim)                                                |
|  ┌────────────────────────┐                                                       |
|  │ 2x2 Spatial Merging    │ 576 patches → 144 visual tokens (3072 dim)            |
|  └────────────────────────┘                                                       |
|          │                                                                        |
|          ▼                                                                        |
|  ┌────────────────────────┐                                                       |
|  │ 2-Layer MLP Projector  │ ★ TRAINABLE (~10.5M params)                           |
|  │ (3072 → 2048/768 dim)  │ GELS activation + Bias                                 |
|  └────────────────────────┘                                                       |
|          │                                                                        |
|          ▼ Visual Embeddings                                                      |
|  ┌────────────────────────┐                                                       |
|  │ Splicer Module         │ Injects visual tokens at <image> tag positions        |
|  └────────────────────────┘                                                       |
|          │                                                                        |
|          ▼ Continuous Embeddings                                                  |
|  ┌────────────────────────┐                                                       |
|  │ Nylon Language Model   │ 100% FROZEN (Loaded from checkpoints/rl/best.pt)      |
|  │ (Transformer Backbone) │ Predicts next-token cross-entropy loss                |
|  └────────────────────────┘                                                       |
+-----------------------------------------------------------------------------------+
```

### Why is the LLM frozen?
If you immediately train the LLM weights while visual features are unaligned, the LLM suffers **catastrophic forgetting**—it loses its pre-trained reasoning, coding, and language syntax while attempting to interpret noisy visual signals. Keeping the LLM and Vision Encoder 100% frozen forces the 2-layer MLP projector to do all the heavy lifting of language-vision translation.

### Parameter Breakdown
| Module | Parameters | Status | Purpose |
| :--- | :--- | :--- | :--- |
| **Vision Encoder** (SigLIP-Base) | ~86M | **100% Frozen** | Extracts semantic visual features from 384x384 images |
| **Multimodal Projector** | ~10.5M | **Trainable** | Maps 3072-dim merged features to LLM embedding dimension |
| **Nylon LLM** | ~124M–350M+ | **100% Frozen** | Language backbone providing next-token supervision |

---

## 2. Inputs and Outputs

* **Input Data**:
  * `output/vision/train.jsonl` (Document OCR, ChartQA, AI2D diagrams, ScreenQA, VQAv2)
  * `output/vision/val.jsonl`
* **Input Checkpoint**:
  * `checkpoints/rl/best.pt` (Pretrained Nylon LLM model containing `model_config`)
* **Output Artifact**:
  * `checkpoints/vision/projector_stage1.pt` (Self-contained projector weights + metadata)

---

## 3. YAML Configuration

File: [`config/yaml/vision/train_projector.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/vision/train_projector.yaml)

```yaml
# Nylon Vision Stage 1 Alignment Training Configuration
# Focuses exclusively on warming up the Multimodal Projector while keeping ViT & LLM frozen.

training:
  stage: "stage1_projector_alignment"
  learning_rate: 0.001
  weight_decay: 0.01
  adam_beta1: 0.9
  adam_beta2: 0.95
  adam_eps: 1.0e-8
  max_grad_norm: 1.0

  epochs: 1
  batch_size: 16
  gradient_accumulation_steps: 4
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  min_lr_ratio: 0.01

data:
  train_file: "output/vision/train.jsonl"
  val_file: "output/vision/val.jsonl"
  max_seq_len: 2048

model:
  llm_checkpoint: "checkpoints/rl/best.pt"
  tokenizer_dir: "models/v3/tokenizer"

vision:
  encoder: "google/siglip-base-patch16-384"
  image_size: 384
  patch_size: 16
  num_visual_tokens: 144

checkpoints:
  output_dir: "checkpoints/vision"
  save_interval_steps: 500
  keep_last_n_checkpoints: 3

logging:
  log_interval_steps: 10
  tensorboard: false
  wandb: false
```

### Key Parameter Explanations
* `training.learning_rate: 0.001`: A relatively high learning rate (1e-3) is used because only the small ~10.5M parameter MLP is learning from scratch.
* `training.gradient_accumulation_steps: 4`: Effective batch size = `16 * 4 = 64`.
* `vision.encoder: "google/siglip-base-patch16-384"`: The pre-trained Google SigLIP backbone. Automatically detected and downloaded if not present locally.
* `vision.num_visual_tokens: 144`: 576 raw patches downsampled by 2x2 spatial merging into 144 tokens.
* `model.llm_checkpoint`: Path to your base model. Architecture parameters are inferred directly from the checkpoint's internal `model_config`.

---

## 4. Execution Commands

### Production Run (GPU Server)
```bash
python3 cli/vision/train_projector.py \
  --config config/yaml/vision/train_projector.yaml
```

### Optional CLI Overrides
```bash
python3 cli/vision/train_projector.py \
  --config config/yaml/vision/train_projector.yaml \
  --lr 0.0005 \
  --batch-size 8 \
  --output-dir checkpoints/vision_experiment_1
```

---

## 5. Checkpoint Metadata Structure

When Stage 1 completes, `projector_stage1.pt` is saved with full configuration metadata embedded:

```python
{
    "stage": 1,
    "projector_state_dict": OrderedDict(...),    # 10.5M projector weights
    "trainable_params": 10489856,
    "llm_dim": 768,                              # Matches LLM embedding dimension
    "vision_dim": 768,
    "max_visual_tokens": 144,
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
        "stage": "stage1_projector_alignment",
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "max_grad_norm": 1.0,
        "epochs": 1,
        "batch_size": 16,
        "gradient_accumulation_steps": 4,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "min_lr_ratio": 0.01,
        "save_interval_steps": 500,
    },
    "data_config": {
        "train_file": "output/vision/train.jsonl",
        "val_file": "output/vision/val.jsonl",
        "max_seq_len": 2048,
    }
}
```

Downstream stages (Stage 2 Instruction Tuning and Stage 3 DPO) inspect this checkpoint directly to initialize their architecture without requiring manual dimension flags.
