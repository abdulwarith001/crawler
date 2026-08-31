# Normalization Subsystem (`llm/normalization`)

The **Normalization Subsystem** provides precision-engineered normalization layers for custom GPT models, supporting both classical **Layer Normalization** (`nn.LayerNorm`) and modern **Root Mean Square Normalization** (`GPTRMSNorm` / Llama 3 & Qwen 2.5 style).

---

## 1. Core Architectures

### A. Root Mean Square Normalization (`GPTRMSNorm`)
RMSNorm scales the activation inputs by the root mean square without subtracting the mean, eliminating computational overhead while maintaining activation stability:

$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

* **Zero Mean Centering**: Avoids $O(d)$ mean calculation.
* **Bias-Free**: Operates with a learnable scale parameter $\gamma \in \mathbb{R}^d$ and zero additive bias ($b=0$).
* **Memory & Throughput**: Reduces normalization latency by ~50% compared to standard LayerNorm.

### B. Dynamic Layer Norm Dispatcher (`GPTLayerNorm`)
`GPTLayerNorm` acts as a unified factory/wrapper that inspects `norm_type` (`"rmsnorm"` or `"layernorm"`) and delegates execution:
* When `norm_type="rmsnorm"`: Dispatches to `GPTRMSNorm`.
* When `norm_type="layernorm"`: Dispatches to standard `nn.LayerNorm`.

---

## 2. Configuration Options (`NormalizationConfig`)

| Attribute | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `normalized_shape` | `int` / `Tuple[int]` | `768` | Hidden dimension $d$ of input tensor. |
| `norm_type` | `str` | `"rmsnorm"` | Normalization type: `"rmsnorm"` or `"layernorm"`. |
| `eps` | `float` | `1e-5` | Small numerical epsilon to prevent division by zero. |
| `elementwise_affine` | `bool` | `True` | Whether to include learnable scaling weights $\gamma$. |
| `bias` | `bool` | `False` | Whether to include learnable bias $b$ (LayerNorm only). |

---

## 3. Usage Example

```python
import torch
from llm.normalization import GPTRMSNorm, GPTLayerNorm, NormalizationConfig

# 1. Direct GPTRMSNorm
rms_layer = GPTRMSNorm(normalized_shape=2560, eps=1e-5)
x = torch.randn(2, 32, 2560)
out = rms_layer(x)  # Shape: (2, 32, 2560)

# 2. Config-driven Dispatcher
config = NormalizationConfig(normalized_shape=2560, norm_type="rmsnorm")
norm_layer = GPTLayerNorm(config)
out = norm_layer(x)
```
