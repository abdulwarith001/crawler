# Loss Subsystem (`llm/loss`)

The **Loss Subsystem** computes autoregressive next-token prediction loss for custom GPT models, featuring **Label Shifting**, **Label Smoothing**, and **Auxiliary Z-Loss Regularization** (PaLM / Llama 3 style).

---

## 1. Mathematical Formulations

### A. Next-Token Cross Entropy Loss ($\mathcal{L}_{\text{CE}}$)
For sequence token predictions with vocabulary logits $z \in \mathbb{R}^{V}$ and target token ID $y$:

$$\mathcal{L}_{\text{CE}} = - \log \left( \frac{e^{z_y}}{\sum_{j=1}^V e^{z_j}} \right) = -z_y + \log \sum_{j=1}^V e^{z_j}$$

### B. Auxiliary Z-Loss Regularization ($\mathcal{L}_{\text{z}}$)
During massive pre-training (500B+ tokens), logits can drift to arbitrarily large magnitudes, leading to numerical underflow/overflow in BF16/FP16 mixed precision. Z-Loss penalizes the log partition function $\log Z = \log \sum e^{z_j}$:

$$\mathcal{L}_{\text{z}} = \text{weight} \cdot \left( \log \sum_{j=1}^V e^{z_j} \right)^2 = \text{weight} \cdot \left( \text{logsumexp}(z) \right)^2$$

### C. Total Composite Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{z}}$$

---

## 2. Configuration Options (`LossConfig`)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `ignore_index` | `int` | `-100` | Target token ID to ignore during loss computation. |
| `label_smoothing` | `float` | `0.0` | Label smoothing factor in $[0.0, 1.0)$. |
| `reduction` | `str` | `"mean"` | Reduction mode: `"mean"`, `"sum"`, or `"none"`. |
| `shift_labels` | `bool` | `True` | Whether to automatically shift logits and labels by 1. |
| `z_loss_weight` | `float` | `0.0` | Auxiliary Z-loss weight (recommended: `1e-4` during pre-training). |

---

## 3. Usage Example

```python
import torch
from llm.loss import GPTCrossEntropyLoss, LossConfig

# 1. Instantiate with Z-Loss regularization
loss_fn = GPTCrossEntropyLoss(z_loss_weight=1e-4, shift_labels=True)

# 2. Compute loss directly on raw model output (B, L, V) and targets (B, L)
logits = torch.randn(2, 32, 65536, requires_grad=True)
targets = torch.randint(0, 65536, (2, 32))

loss = loss_fn(logits, targets)
loss.backward()
```
