# Attention Subsystem (`llm/attention`)

The **Attention Subsystem** implements causal multi-head self-attention mechanisms with native support for **Grouped-Query Attention (GQA)**, **Multi-Head Attention (MHA)**, **Rotary Positional Embeddings (RoPE)**, and **PyTorch SDPA / FlashAttention**.

---

## 1. Grouped-Query Attention (GQA) Architecture

In standard Multi-Head Attention (MHA), every Query head has its own Key and Value head ($h_q = h_{kv}$). In **Grouped-Query Attention (GQA)**, multiple Query heads share a single Key/Value head:

```text
  Query Heads (32)        Key / Value Heads (8)
  ┌───┬───┬───┬───┐          ┌───┐
  │Q0 │Q1 │Q2 │Q3 │  ───►    │KV0│  (Group 0, 4:1 Ratio)
  └───┴───┴───┴───┘          └───┘
  ┌───┬───┬───┬───┐          ┌───┐
  │Q4 │Q5 │Q6 │Q7 │  ───►    │KV1│  (Group 1, 4:1 Ratio)
  └───┴───┴───┴───┘          └───┘
         ...                  ...
```

* **KV-Cache Memory Reduction**: In our 3B preset ($h_q = 32, h_{kv} = 8$), KV-cache memory traffic is slashed by **75%** ($4\times$ reduction).
* **Throughput**: Accelerates inference generation and enables substantially longer context lengths (4k to 32k tokens).

---

## 2. Projection Pipeline (`QKVProjection`)

* **Fused Linear Projection (MHA)**: Projects $(x) \rightarrow (Q, K, V)$ via a single fused matrix $W_{\text{qkv}} \in \mathbb{R}^{d \times 3d}$.
* **Asymmetric GQA Linear Projections**: Projects $Q \in \mathbb{R}^{d \times (h_q \cdot d_k)}$ and separate $K, V \in \mathbb{R}^{d \times (h_{kv} \cdot d_k)}$.
* **Output Projection**: Merges attention heads and projects back to hidden dimension: $W_o \in \mathbb{R}^{d \times d}$.

---

## 3. Attention Execution Pipeline

1. **Projection**: $x \rightarrow Q, K, V$.
2. **Reshape**: $Q: (B, h_q, L, d_k)$, $K, V: (B, h_{kv}, L, d_k)$.
3. **RoPE**: Apply relative rotational positional embeddings to $Q$ and $K$.
4. **Head Repetition**: When $h_q > h_{kv}$, repeat-interleave $K$ and $V$ across query groups:
   $$\text{repeat\_kv}(K, \text{num\_repeats} = h_q / h_{kv})$$
5. **FlashAttention / SDPA**: Compute $\text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$ using hardware-accelerated kernels.
6. **Output Projection**: Concatenate heads and multiply by $W_o$.

---

## 4. Configuration Parameters (`AttentionConfig`)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `embedding_dim` | `int` | `768` | Model hidden dimension $d$. |
| `num_heads` | `int` | `12` | Number of Query attention heads $h_q$. |
| `num_kv_heads` | `int` | `None` (equals $h_q$) | Number of Key/Value attention heads $h_{kv}$. |
| `rotary_embeddings` | `bool` | `True` | Whether RoPE is enabled. |
| `rope_theta` | `float` | `1000000.0` | Base frequency for rotary embeddings. |
| `dropout` | `float` | `0.0` | Attention dropout rate. |
| `bias` | `bool` | `False` | Whether linear projections include additive bias. |
