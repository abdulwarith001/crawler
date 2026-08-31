# FeedForward Subsystem (`llm/feedforward`)

The **FeedForward Subsystem** implements MLP transformation layers for custom GPT models, supporting classical **GELU FFNs** and modern **SwiGLU Gated Bilinear Networks** (Llama 3, Mistral, Qwen 2.5).

---

## 1. SwiGLU Gated FeedForward Architecture

In **SwiGLU** (Swish Gated Linear Unit), the network splits the upward transformation into a **Gate projection** and an **Up projection**, applying elementwise multiplication before the **Down projection**:

$$\text{FFN}_{\text{SwiGLU}}(x) = \left( \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right) W_{\text{down}}$$

```text
               Input Tensor x (B, L, d)
                      │
            ┌─────────┴─────────┐
            ▼                   ▼
    Gate Projection      Up Projection
      (W_gate)              (W_up)
            │                   │
            ▼                   │
       SiLU(x·W_gate)           │
            │                   │
            └─────────┬─────────┘
                      ▼
            Elementwise Multiply (⊙)
                      │
                      ▼
               Down Projection
                  (W_down)
                      │
                      ▼
               Output (B, L, d)
```

* **Parameters & Hidden Dimension**: Typically uses $d_{\text{mlp}} \approx \frac{8}{3} d$ (e.g. 7680 for $d=2560$) to achieve equivalent FLOPs to classical $4d$ GELU networks while delivering substantially lower perplexity per parameter.
* **Bias-Free**: Uses `bias=False` for zero additive offsets.

---

## 2. Classical GELU / ReLU Architecture
* Forward pass: $\text{FFN}_{\text{GELU}}(x) = \text{GELU}(x W_{\text{fc}}) W_{\text{proj}}$.
* Automatically selected when `activation="gelu"` or `"relu"`.

---

## 3. Configuration Parameters (`FeedForwardConfig`)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `embedding_dim` | `int` | `768` | Model hidden dimension $d$. |
| `hidden_dim` | `int` | `3072` | Intermediate MLP hidden dimension $d_{\text{mlp}}$. |
| `activation` | `str` | `"swiglu"` | Activation function: `"swiglu"`, `"gelu"`, `"relu"`, `"silu"`. |
| `dropout` | `float` | `0.0` | Dropout probability. |
| `bias` | `bool` | `False` | Whether linear layers have learnable biases. |
