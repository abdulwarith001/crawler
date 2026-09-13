# ⚡ Stage 3 DPO Training Platform Guide

The **DPO Training Engine** optimizes the trainable Policy Model ($\pi_\theta$) against the frozen Reference Model ($\pi_{\text{ref}}$) using the Bradley-Terry preference loss without training an explicit reinforcement learning reward model.

---

## 🧮 1. Mathematical Loss & Implicit Rewards

$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

* **Implicit Rewards:** $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$
* **Reward Margin:** $\Delta \hat{r} = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$
* **Accuracy:** $\mathbb{I}[\hat{r}_\theta(x, y_w) > \hat{r}_\theta(x, y_l)]$

---

## 🏗️ 2. Dual-Model Architecture & Memory Optimization

* **Concatenated $2B$ Forward:** Chosen and rejected inputs are concatenated along the batch dimension:
  ```python
  concatenated_inputs = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
  ```
  This reduces PyTorch kernel launches and maximizes GPU compute utilization.
* **Frozen Reference Invariant:** All parameters of $\pi_{\text{ref}}$ have `requires_grad = False` and execute strictly within `torch.no_grad()`, proven to remain 100% bitwise immutable.
* **Prompt Loss Masking:** Prompt tokens receive label `-100`, ensuring rewards evaluate strictly on assistant-generated tokens.

---

## ⚙️ 3. Configuration Reference (`config/yaml/dpo/dpo.yaml`)

```yaml
starting_checkpoint: "checkpoints/rl/best.pt"
reference_checkpoint: "checkpoints/rl/best.pt"
output_dir: "checkpoints/dpo"
context_length: 4096

beta: 0.1
length_normalization: true
learning_rate: 5.0e-6
min_learning_rate: 5.0e-7
weight_decay: 0.01
warmup_steps: 100
epochs: 1
max_steps: 2500

micro_batch_size: 2
gradient_accumulation_steps: 4
gradient_clipping: 1.0
mixed_precision: "bf16"

log_interval: 10
eval_interval: 100
checkpoint_interval: 500
max_checkpoints_to_keep: 3
early_stopping_patience: null
```

---

## 🚀 4. Execution Commands

### Distributed Multi-GPU (2x RTX 5090):
```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONPATH=. torchrun --nproc_per_node=2 \
  -m cli.dpo.train.train_dpo \
  --config config/yaml/dpo/dpo.yaml
```

### Single GPU / Dry-Run Testing:
```bash
PYTHONPATH=. python3 cli/dpo/train/train_dpo.py --config config/yaml/dpo/dpo.yaml --dry_run --max_steps 5
```
