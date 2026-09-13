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
[8. Capability & Pillar Classify]      (5 Pillars: Conversation, Tools, Code, Reasoning, Constraints)
         ↓
[9. Configurable Contamination]        (Exact hash, N-gram, token sequence exclusion)
         ↓
═══════════════════════════════════════════════════════════════════════════════════
        📦 PERSISTENT CURATED CANDIDATE POOLS (output/sft/curated/<pillar>.jsonl)
        ├── conversation.jsonl (25,000 candidates)
        ├── tools.jsonl        (17,014 candidates)
        ├── reasoning.jsonl    (20,000 candidates)
        ├── code.jsonl         (15,000 candidates)
        └── constraints.jsonl  (5,080 candidates)
═══════════════════════════════════════════════════════════════════════════════════
         ↓
[10. Deterministic Mixture Sampler]    (Pillars: 39% Conv, 25% Tools, 15% Code, 15% Reason, 6% Constraints)
         ↓
[11. Group-Aware Splitter]             (95% Train / 5% Val, seed-fixed, zero duplicate leak)
         ↓
[12. Final Export & Audit Manifest]    (True Tokenizer statistics, dataset card, SHA-256 lineage)
```

---

## 🎯 The 5 SFT Training Pillars

The dataset is partitioned into 5 capability pillars configured via [`config/yaml/sft/sft_data.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/sft/sft_data.yaml):

| Pillar | Target Share | Target Samples | Sources | Primary Objective |
| :--- | :---: | :---: | :--- | :--- |
| **Conversation** | **39.0%** | **23,400** | `ultrachat` | Multi-turn conversational flow, explanation depth, and dialogue coherence. |
| **Tools** | **25.0%** | **15,000** | `custom_verified_tools` | Function calling schema (`<|tool_call|>`), argument extraction, and tool response synthesis. |
| **Code** | **15.0%** | **9,000** | `magicoder` | Python functions, algorithms, data structures, and syntax precision. |
| **Reasoning** | **15.0%** | **9,000** | `numina_math`, `open_orca` | Multi-step mathematical derivations, word problems, and chain-of-thought. |
| **Constraints** | **6.0%** | **3,600** | `tulu_constraints`, `custom_identity` | Hard formatting constraints, length caps, and Nylon V1 creator attribution. |
| **Total** | **100.0%** | **60,000** | — | **57,000 Train / 3,000 Validation Split** |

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

## ⚡ CLI Pipeline Execution

```bash
# Build production dataset (60,000 samples)
python3 -m cli.sft.data.build_dataset --config config/yaml/sft/sft_data.yaml

# Back up output artifacts to Hugging Face
python3 backup/backup.py --paths output/sft/final
```
