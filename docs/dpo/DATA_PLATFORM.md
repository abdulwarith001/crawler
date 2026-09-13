## 🎯 1. Target Corpus Composition (20,000 Pairs across 4 Pillars)

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 20,000 PURE ALIGNMENT DPO PREFERENCE DATASET MIXTURE (STAGE 5)                          │
├──────────────────────┬─────────┬──────────────────────────────────┬─────────────────────┤
│ Pillar               │ Weight  │ Curated Datasets                 │ Key Capabilities    │
├──────────────────────┼─────────┼──────────────────────────────────┼─────────────────────┤
│ 1. Directness        │ 30%     │ UltraFeedback (Directness split) │ Zero-preamble, direct│
│ 2. Formatting        │ 25%     │ UltraFeedback (Constraints split)│ Negative constraints│
│ 3. Safety & Persona  │ 25%     │ HH-RLHF + Nylon Safety & Identity│ Non-preachy, Nylon  │
│ 4. Code Aesthetics   │ 20%     │ UltraFeedback (Code Style split) │ Clean typing, PEP 8 │
└──────────────────────┴─────────┴──────────────────────────────────┴─────────────────────┘
```

> [!NOTE]
> **Separation of Reasoning vs. Alignment**:
> Mathematical truth and code logic correctness are verified deterministically via unit tests and SymPy in **Stage 4 Verifiable RL (GRPO)**. DPO is reserved purely for conversational polish, anti-sycophancy, strict negative constraint following, non-preachy refusals, and zero-preamble directness (beginning directly with the answer or artifact without conversational fluff).

---

## 🛡️ 2. Strict Competitor Identity Scrubber (`DPOIdentityFilter`)

To strictly protect the **Nylon V1** identity established during Stage 2 SFT, the DPO pipeline runs a comprehensive regex scrubber:
* Filters out any preference pair where the `chosen` response claims to be built/created by **OpenAI, ChatGPT, Anthropic, Claude, Google, Gemini, Meta, LLaMA, Mistral, DeepSeek, Qwen, or Alibaba**.
* Prevents the model from accidentally learning rival AI corporate identities through public preference datasets.

---

## 🛠️ 3. Platform Architecture (`llm/dpo/data/`)

```
llm/dpo/data/
├── models.py                   # Data schemas (DPOPreferencePair, DPODatasetManifest)
├── adapters.py                 # Source adapters (HuggingFace, Local JSONL, Nylon Identity & Safety)
├── identity_pairs.py           # 150 handcrafted, diverse Nylon identity & anti-fabrication pairs
├── safety_pairs.py             # 200 handcrafted, non-preachy safety & benign compliance pairs
├── dedup.py                    # SHA-256 prompt deduplication & identical pair filters
├── splitting.py                # Deterministic train/val split (90% / 10%)
├── manifest.py                 # Dataset provenance & cryptographic hash tracker
├── pipeline.py                 # DPODataPipeline orchestrator (YAML single source of truth)
├── formatting.py               # Dialogue role formatter (User/Assistant headers)
├── dataset.py                  # PyTorch DPODataset with -100 prompt masking
└── collate.py                  # DPODataCollator with dynamic batch padding to 4096
```

---

## ⚙️ 4. Configuration Reference (`config/yaml/dpo/dpo_data.yaml`)

```yaml
version: "1.1.0"
target_pairs: 20000
validation_split: 0.10
seed: 42
output_dir: "output/dpo"

pillars:
  directness:
    weight: 0.30
    sources:
      - name: "ultrafeedback_directness"
        dataset_name: "HuggingFaceH4/ultrafeedback_binarized"
        split: "train_prefs"
        max_quota: 8000

  formatting:
    weight: 0.25
    sources:
      - name: "ultrafeedback_constraints"
        dataset_name: "HuggingFaceH4/ultrafeedback_binarized"
        split: "train_prefs"
        max_quota: 7000

  safety:
    weight: 0.25
    sources:
      - name: "anthropic_hh_safety"
        dataset_name: "Anthropic/hh-rlhf"
        split: "train"
        max_quota: 6000
      - name: "nylon_safety_behavior"
        format: "nylon_safety"
        max_quota: 200
      - name: "nylon_identity_anchor"
        format: "nylon_identity"
        max_quota: 150

  code_aesthetics:
    weight: 0.20
    sources:
      - name: "ultrafeedback_code_aesthetics"
        dataset_name: "HuggingFaceH4/ultrafeedback_binarized"
        split: "train_prefs"
        max_quota: 5000

filters:
  deduplicate_prompts: true
  filter_identical_responses: true
  filter_competitor_identity: true
  min_prompt_length: 5
  min_response_length: 5
  max_sequence_length: 4096
```

---

## 🚀 5. CLI Execution & Inspection

```bash
# Build the production dataset:
PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo/dpo_data.yaml

# Inspect formatted pairs:
PYTHONPATH=. python3 cli/dpo/data/inspect_dpo.py --file output/dpo/train.jsonl --num_samples 3
```

---

## 📋 6. Dataset Manifest (`dataset_manifest.json`)

Every build generates an atomic manifest recording provenance:
* Total pairs (20,000), train pairs (18,000), validation pairs (2,000).
* Domain breakdown (directness, formatting, safety, code aesthetics).
* SHA-256 cryptographic file hashes for bitwise auditability.
