# 🏗️ SFT Data Platform Architecture & Engineering Guide

A deterministic, source-agnostic, and auditable SFT dataset engineering platform built from first principles for foundation model post-training.

---

## 🏛️ Pipeline Stage Architecture

```
[1. Source Registry]
         ↓
[2. Acquisition / Raw Cache]          (Atomic download, SHA-256 checksums, revision pinning)
         ↓
[3. Generic Schema Adapters]           (Raw JSON/Parquet → Canonical SFTSample)
         ↓
[4. Normalization Engine]              (Conservative whitespace, role harmonization, multi-turn preservation)
         ↓
[5. Structural & Code Validation]      (Deterministic Markdown ``` repair, turn integrity)
         ↓
[6. Quality & Boilerplate Filter]      (Length thresholds, fluff stripping with recorded transformations)
         ↓
[7. Multi-Level Deduplication]         (Exact conversation, Prompt-match, MinHash/LSH near-duplicate)
         ↓
[8. Capability & Pillar Classify]      (Pillars: Code, Reasoning, Conversation, Constraints)
         ↓
[9. Configurable Contamination]        (Exact hash, N-gram, token sequence exclusion)
         ↓
═══════════════════════════════════════════════════════════════════════════════════
        📦 PERSISTENT CURATED CANDIDATE POOLS (output/sft/curated/<pillar>.jsonl)
═══════════════════════════════════════════════════════════════════════════════════
         ↓
[10. Deterministic Mixture Sampler]    (Pillar ratios: 35/30/25/10, source caps, seed-fixed)
         ↓
[11. Group-Aware Splitter]             (95% Train / 5% Val, seed-fixed, zero duplicate leak)
         ↓
[12. Final Export & Audit Manifest]    (True Tokenizer statistics, dataset card, SHA-256 lineage)
```

---

## 📦 Canonical Data Model (`SFTSample`)

Every sample uses the unified schema with deterministic hash identity (`f"{source}_{source_id}_{short_hash}"`):

```json
{
  "id": "magicoder_42_a1b2c3d4e5",
  "pillar": "code",
  "capabilities": ["code_generation", "algorithms"],
  "messages": [
    {"role": "user", "content": "Write a quicksort function in Python."},
    {"role": "assistant", "content": "```python\ndef quicksort(arr):\n    ...\n```"}
  ],
  "provenance": {
    "source_name": "magicoder",
    "source_id": "42",
    "dataset_revision": "main",
    "transformations_applied": ["repaired_code_fence", "stripped_boilerplate"]
  }
}
```

---

## 🔌 Generic Source Adapters

Adapters convert arbitrary raw record formats into `SFTSample`:

| Adapter | Source Schema | Example Datasets |
|---|---|---|
| **`alpaca`** | `instruction`, `input`, `output` | `CodeAlpaca`, `NuminaMath-CoT`, `OpenOrca` |
| **`sharegpt`** | `conversations: [{"from": "human"\|"gpt", "value": "..."}]` | `ShareGPT`, `LMSYS-Chat-1M` |
| **`messages`** | `messages: [{"role": "user"\|"assistant", "content": "..."}]` | `UltraChat-200k`, `Magicoder` |

---

## 💻 CLI Commands

### 1. Build Full Production SFT Dataset:
```bash
python -m cli.sft.data.build_dataset --config config/yaml/sft_data.yaml
```

### 2. Fast Development Build (Small Slice):
```bash
python -m cli.sft.data.build_dataset --target 1000 --limit-per-source 500
```

### 3. Fetch & Cache Raw Sources Only:
```bash
python -m cli.sft.data.fetch_sources
```

### 4. Inspect Samples & Manifest:
```bash
python -m cli.sft.data.inspect_sft --file output/sft/final/train.jsonl -n 5
```

---

## ➕ How to Add a New SFT Source

To add a new instruction dataset (e.g. `MyNewDataset`), simply add an entry to [`config/yaml/sft_data.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/sft_data.yaml):

```yaml
pillars:
  code:
    sources:
      - name: "my_new_dataset"
        adapter: "alpaca"              # or "messages" / "sharegpt"
        url: "https://huggingface.co/datasets/.../data.json"
        format: "json"
        max_quota: 10000
        pillar: "code"
        capabilities: ["code_generation"]
```
**Zero Python code modifications required.**
