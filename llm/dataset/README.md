# Sharded Dataset & Data Engine (`llm/dataset`)

The **Dataset Subsystem** provides high-throughput, memory-efficient data streaming architectures for multi-billion token pre-training, supporting **Zero-Copy Sharded Datasets** and **Dynamic Multi-Source Weighted Mixers**.

---

## 1. Core Data Modules

### A. Zero-Copy Sharded Streaming Dataset (`ShardedGPTDataset`)
Designed to stream through massive 1TB+ pre-training corpora split across thousands of binary chunk files (`shard_00000.bin` to `shard_NNNNN.bin`):

* **Zero-Copy Memory Mapping**: Uses `np.memmap` in read-only mode, mapping only one active shard into RAM at a time (<100MB RAM footprint).
* **Multi-GPU Rank Partitioning**: Automatically divides shards among distributed processes (`rank`, `world_size`) using deterministic round-robin assignment.
* **Exact Checkpoint Resumption**: Serializes `(current_epoch, current_shard_idx, token_offset)` in `state_dict()` for 100% bit-exact training resumption.

### B. Dynamic Multi-Source Weighted Mixer (`WeightedDataMixer`)
Dynamically blends independent domain streams on the fly without physically re-encoding or merging terabytes of files on disk:

```python
from llm.dataset import ShardedGPTDataset, WeightedDataMixer

# Ingest independent domain shards
code_stream = ShardedGPTDataset("data/shards/code", context_length=4096)
math_stream = ShardedGPTDataset("data/shards/math", context_length=4096)
text_stream = ShardedGPTDataset("data/shards/text", context_length=4096)
chat_stream = ShardedGPTDataset("data/shards/chat", context_length=4096)

# Blend with custom pre-training recipe
mixer = WeightedDataMixer(
    sources={
        "code": (code_stream, 0.50),      # 50% Code
        "math": (math_stream, 0.25),      # 25% Math & Reasoning
        "text": (text_stream, 0.20),      # 20% Textbooks & Science
        "chat": (chat_stream, 0.05),      # 5% Multi-turn Dialogues
    },
    seed=42,
)
```

---

## 2. API Reference

### `ShardedGPTDataset`
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `shard_paths` | `str` / `List[str]` | — | Directory containing `.bin` shards or list of paths. |
| `context_length` | `int` | `4096` | Sequence context length $L$. |
| `dtype` | `np.dtype` | `np.uint16` | Token integer data type (`uint16` for $V < 65536$). |
| `rank` | `int` | `0` | Distributed process rank. |
| `world_size` | `int` | `1` | Total distributed process count. |
| `shuffle_shards` | `bool` | `True` | Shard order shuffling per epoch. |
| `infinite` | `bool` | `True` | Continuously loops over shards indefinitely. |
