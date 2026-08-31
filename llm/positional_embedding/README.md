# Positional Embedding Subsystem (`llm/positional_embedding`)

The **Positional Embedding Subsystem** manages token position encoding for the transformer stack, supporting both classical **Learned Positional Embeddings** and modern high-frequency **Rotary Positional Embeddings (RoPE)**.

---

## 1. Core Embeddings

### A. Rotary Positional Embeddings (`RotaryEmbedding` / RoPE)
RoPE applies rotational transformations directly to Query ($Q$) and Key ($K$) head tensors in attention:

$$R_{\Theta, m}^d = \text{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$

where each 2D rotation matrix is given by:

$$R_{\theta_i, m} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix}, \quad \theta_i = \theta_{\text{base}}^{-2(i-1)/d}$$

* **Dynamic Cosine/Sine Frequency Cache**: Precomputed frequency cache avoids recalculation per forward step.
* **High Base Theta ($\theta = 1{,}000{,}000$)**: Extends context window capacity from 4k up to 32k–128k without frequency saturation (Llama 3 / Qwen 2.5 standard).
* **Zero Parameter Overhead**: Bypasses the learned positional table $L \times d$, saving parameter footprint and allowing variable sequence lengths during inference.

### B. Learned Positional Embeddings (`GPTPositionalEmbedding`)
* Classical GPT-2 style learned look-up table: $W_{\text{pos}} \in \mathbb{R}^{L_{\text{ctx}} \times d}$.
* Automatically disabled when `rotary_embeddings=True` in `ModelConfig`.

---

## 2. Functions & API

### `RotaryEmbedding`
```python
from llm.positional_embedding import RotaryEmbedding, apply_rotary_pos_emb

# 1. Instantiate RoPE module with head dimension and base theta
rope = RotaryEmbedding(dim=80, max_seq_len=4096, theta=1000000.0)

# 2. Get cosine and sine rotation matrices
cos, sin = rope(seq_len=128, device=x.device, dtype=x.dtype)

# 3. Apply rotation to Query and Key tensors (B, num_heads, L, head_dim)
q_rot = apply_rotary_pos_emb(q, cos, sin)
k_rot = apply_rotary_pos_emb(k, cos, sin)
```

---

## 3. Mathematical Half-Rotation Implementation
The half-rotation function $\text{rotate\_half}(x)$ operates on the final head dimension:

$$\text{rotate\_half}(x) = [-x_{2}, x_{1}, -x_{4}, x_{3}, \dots]$$

$$\text{apply\_rotary\_pos\_emb}(x, \cos, \sin) = (x \odot \cos) + (\text{rotate\_half}(x) \odot \sin)$$
