# Stage 3: Multimodal Direct Preference Optimization (MM-DPO)

Stage 3 aligns the instruction-tuned vision model with human preference and visual factual grounding. It explicitly penalizes object hallucinations, invented numerical values, and ungrounded visual speculations.

---

## 1. Core Intuition & Mathematical Objective

Vision-language models naturally suffer from **visual hallucination** (e.g. confidently asserting that a person or object exists in an image when it does not, or misreading values on a chart axis).

Direct Preference Optimization (DPO) optimizes the policy model $\pi_\theta$ directly using pairwise preference feedback without training an unstable reward model:

$$\mathcal{L}_{\text{MM-DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

* $x$: The multimodal prompt (image visual tokens + user question).
* $y_w$ (`chosen`): Factual, grounded response adhering strictly to image evidence.
* $y_l$ (`rejected`): Hallucinated, speculative, or numerically erroneous response.
* $\pi_{\text{ref}}$: Frozen reference policy loaded directly from Stage 2 (`instruct_tier_b.pt`).
* $\beta$: Temperature parameter controlling divergence penalty from the reference model (default: `0.1`).

```
                              STAGE 3 DPO FLOW
                              
         [ Image + Question ]
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
 ┌───────────────┐   ┌────────────────┐
 │  Policy Model │   │Reference Model │
 │  π_θ (Train)  │   │  π_ref (Frozen)│
 └───────────────┘   └────────────────┘
         │                   │
         ▼                   ▼
    log π_θ(y_w)        log π_ref(y_w)
    log π_θ(y_l)        log π_ref(y_l)
         │                   │
         └─────────┬─────────┘
                   ▼
         [ Bradley-Terry Loss ]
                   │
                   ▼ Updates: Policy Projector + Policy LoRA Adapters
```

---

## 2. Inputs and Outputs

* **Input Data**:
  * `output/vision/dpo/train.jsonl` (Pairs containing `prompt`, `chosen`, `rejected`, and `image`)
  * `output/vision/dpo/val.jsonl`
* **Input Checkpoints**:
  * `checkpoints/vision/instruct/instruct_tier_b.pt` (Stage 2 checkpoint acting as both policy initialization and frozen reference $\pi_{\text{ref}}$)
* **Output Artifact**:
  * `checkpoints/vision/dpo/dpo_final.pt` (Final aligned multimodal weights + full metadata)

---

## 3. YAML Configuration

File: [`config/yaml/vision/train_dpo.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/vision/train_dpo.yaml)

```yaml
# Nylon Vision: Stage 3 Multimodal Direct Preference Optimization (MM-DPO) Configuration
# Suppresses visual hallucination and enforces numeric precision in charts and diagrams.

version: "1.0"

training:
  stage: 3
  epochs: 1
  batch_size: 2
  gradient_accumulation_steps: 4
  max_grad_norm: 1.0
  warmup_ratio: 0.05
  weight_decay: 0.01

data:
  train_file: "output/vision/dpo/train.jsonl"
  val_file: "output/vision/dpo/val.jsonl"
  max_seq_len: 4096

model:
  llm_checkpoint: "checkpoints/rl/best.pt"
  tokenizer_dir: "models/v3/tokenizer"

vision:
  encoder: "google/siglip-base-patch16-384"
  image_size: 384
  patch_size: 16
  num_visual_tokens: 144

dpo:
  beta: 0.1
  label_smoothing: 0.0
  length_normalization: true

learning_rates:
  projector: 1.0e-5
  lora: 5.0e-5

checkpoints:
  reference_checkpoint: "checkpoints/vision/instruct/instruct_tier_b.pt"
  output_dir: "checkpoints/vision/dpo"
  save_every_steps: 500
```

### Key Parameter Explanations
* `dpo.beta: 0.1`: Controls the conservative penalty. A smaller $\beta$ allows larger policy drift; $\beta=0.1$ is the production standard for stable multimodal alignment.
* `dpo.length_normalization: true`: Normalizes log-probabilities by token count. Prevents the model from mistakenly favoring longer verbose answers over concise factual answers.
* `learning_rates.projector: 1.0e-5` & `lora: 5.0e-5`: Conservative learning rates to refine boundaries without destroying conversational capabilities learned in Stage 2.
* `training.epochs: 1`: Exactly 1 epoch prevents preference overfitting and reward collapse.

---

## 4. Execution Commands

### Production Run:
```bash
python3 cli/vision/train_dpo.py \
  --config config/yaml/vision/train_dpo.yaml
```

### Optional CLI Overrides:
```bash
python3 cli/vision/train_dpo.py \
  --config config/yaml/vision/train_dpo.yaml \
  --beta 0.05 \
  --reference-checkpoint checkpoints/vision/instruct/custom_instruct.pt
```

---

## 5. Checkpoint Metadata Structure

When Stage 3 completes, `dpo_final.pt` is saved with complete lineage:

```python
{
    "stage": 3,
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
        "stage": 3,
        "epochs": 1,
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_grad_norm": 1.0,
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "beta": 0.1,
        "label_smoothing": 0.0,
        "length_normalization": True,
        "lr_projector": 1e-5,
        "lr_lora": 5e-5,
        "lora_rank": 16,
        "save_every_steps": 500,
    },
    "data_config": {
        "train_file": "output/vision/dpo/train.jsonl",
        "val_file": "output/vision/dpo/val.jsonl",
        "max_seq_len": 4096,
    },
    "policy_projector_state_dict": OrderedDict(...),
    "policy_lora_state_dict": OrderedDict(...),
    "trainable_params": 12489856,
}
```

This final checkpoint is ready for deployment in terminal chat or benchmark evaluation.
