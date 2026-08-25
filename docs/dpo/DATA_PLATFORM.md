## 🎯 1. Target Corpus Composition (100,000 Pairs across 4 Pillars)

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ 100,000 MULTI-PILLAR DPO PREFERENCE DATASET MIXTURE                                     │
├──────────────────────┬─────────┬──────────────────────────────────┬─────────────────────┤
│ Pillar               │ Weight  │ Curated Datasets                 │ Key Capabilities    │
├──────────────────────┼─────────┼──────────────────────────────────┼─────────────────────┤
│ 1. Code & Systems    │ 30%     │ CodeFeedback-DPO, UltraFeedback  │ Python/Rust, typing │
│ 2. Math & Reasoning  │ 30%     │ Distilabel Math DPO, Orca DPO    │ Step-by-step proofs │
│ 3. Conversation      │ 30%     │ UltraFeedback, Tulu-V2 DPO       │ Direct, zero fluff  │
│ 4. Safety & Refusal  │ 10%     │ Anthropic HH-RLHF                │ Polite non-preachy  │
└──────────────────────┴─────────┴──────────────────────────────────┴─────────────────────┘
```

---

## 🛡️ 2. Strict Competitor Identity Scrubber (`DPOIdentityFilter`)

To strictly protect the **Nylon V1** identity established during Stage 2 SFT, the DPO pipeline runs a comprehensive regex scrubber:
* Filters out any preference pair where the `chosen` response claims to be built/created by **OpenAI, ChatGPT, Anthropic, Claude, Google, Gemini, Meta, LLaMA, Mistral, DeepSeek, Qwen, or Alibaba**.
* Prevents the model from accidentally learning rival AI corporate identities through public preference datasets.

---

## 🛠️ 2. Platform Architecture (`llm/dpo/data/`)

```
llm/dpo/data/
├── models.py                   # Data schemas (DPOPreferencePair, DPODatasetManifest)
├── adapters.py                 # Streaming adapters (HuggingFace, Local JSONL, Synthetic)
├── dedup.py                    # SHA-256 prompt deduplication & identical pair filters
├── splitting.py                # Deterministic train/val split (90% / 10%)
├── manifest.py                 # Dataset provenance & cryptographic hash tracker
├── pipeline.py                 # DPODataPipeline orchestrator
├── formatting.py               # Dialogue role formatter (User/Assistant headers)
├── dataset.py                  # PyTorch DPODataset with -100 prompt masking
└── collate.py                  # DPODataCollator with dynamic batch padding to 2048
```

---

## ⚙️ 3. Configuration Reference (`config/yaml/dpo_data.yaml`)

```yaml
output_dir: "data/dpo"
train_split: 0.90
seed: 42
max_pairs: 100000

sources:
  huggingface:
    enabled: true
    dataset_name: "HuggingFaceH4/ultrafeedback_binarized"
    split: "train_prefs"
  
  secondary_hf:
    enabled: true
    dataset_name: "intel/orca_dpo_pairs"
    split: "train"

  math_reasoning_hf:
    enabled: true
    dataset_name: "argilla/distilabel-math-preference-dpo"
    split: "train"

filters:
  deduplicate_prompts: true
  filter_identical_responses: true
  min_prompt_length: 5
  min_response_length: 5
```

---

## 🚀 4. CLI Execution & Inspection

```bash
# Build the production dataset:
PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo_data.yaml

# Inspect formatted pairs:
PYTHONPATH=. python3 cli/dpo/data/inspect_dpo.py --file data/dpo/train.jsonl --num_samples 3
```

---

## 📋 5. Dataset Manifest (`dataset_manifest.json`)

Every build generates an atomic manifest recording provenance:
* Total pairs, train pairs (90,000), validation pairs (10,000).
* Domain breakdown (algorithms, mathematics, reasoning, general).
* SHA-256 cryptographic file hashes for bitwise auditability.
