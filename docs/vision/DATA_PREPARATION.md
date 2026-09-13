# 📊 Nylon Vision: Data Preparation & 5-Pillar Platform

This guide documents how training data is curated, downloaded, formatted, and ingested for Nylon Vision models.

---

## 🎯 Stage 1: The 5-Pillar Alignment Platform (500k samples)

Instead of relying on flat image captions or synthetic template dumps, Nylon enforces a **100% native Visual Question Answering (VQA)** distribution across 5 stratified visual domains. The LLM remains frozen while the Multimodal Projector learns precise token-space alignment:

| Pillar | Share | Dataset Source | Format & Representation Objective |
|:---|:---:|:---|:---|
| **1. OCR & Documents** | **25%** | `nielsr/docvqa_1200_examples` | Human document queries (*"what is the date mentioned in this letter?"* $\rightarrow$ *"1/8/93"*). Dense text extraction and layout grounding without OCR noise. |
| **2. Natural Scenes** | **25%** | `Multimodal-Fatima/VQAv2_train` | Authentic human queries over COCO scenes (*"What is this photo taken looking through?"* $\rightarrow$ *"net"*). Objects, colors, counting, and spatial relationships. |
| **3. Charts & Tables** | **20%** | `HuggingFaceM4/ChartQA` | Visual-numerical reasoning over plots, bars, lines, and tables (*"In which year was the value 51?"* $\rightarrow$ *"2014"*). |
| **4. Technical Diagrams** | **20%** | `lmms-lab/ai2d` | Allen Institute diagram VQA benchmark. Structural flowchart sequences, food webs, life cycles, and visual multiple-choice deduction. |
| **5. UI & Screenshots** | **10%** | `bevaya/RICO-ScreenQA-Short` | Mobile and web screen visual grounding (*"What is the default period length?"* $\rightarrow$ *"five days"*). Interactive component identification. |

---

## 🧠 Stage 2: Visual Instruction Tuning (200k samples)

In Stage 2, the LLM backbone is unfrozen (or adapted with LoRA) to learn multi-turn conversation, deliberate reasoning, and complex visual task execution:

| Source | Weight | Dataset Source | Format & Learning Objective |
|:---|:---:|:---|:---|
| **Chart Reasoning** | **25%** | `HuggingFaceM4/ChartQA` | Direct visual information extraction and numerical calculation over chart data. |
| **Document VQA** | **25%** | `nielsr/docvqa_1200_examples` | Exact visual retrieval from structured documents, reports, and invoices. |
| **Diagram Reasoning** | **25%** | `derek-thomas/ScienceQA` | Multi-step scientific deduction. Formatted with balanced reasoning (~40% `<think>...</think>` traces + ~60% direct concise answers). |
| **General Conversation** | **25%** | `HuggingFaceH4/llava-instruct-mix-vsft` | Multi-turn visual dialogues with factual grounding filters to prioritize visual retention across turns over speculative hallucinations. |

---

## 📁 Directory Structure

Running `cli/vision/prepare_data.py` generates the following file hierarchy:

```text
output/vision/
├── images/                        # Stage 1 normalized JPEG images
│   ├── ocr_documents_00000.jpg
│   ├── natural_scenes_00000.jpg
│   ├── charts_tables_00000.jpg
│   ├── technical_diagrams_00000.jpg
│   └── ui_screenshots_00000.jpg
├── train.jsonl                    # Stage 1 training manifest
└── val.jsonl                      # Stage 1 validation manifest

output/vision/instruct/
├── images/                        # Stage 2 normalized JPEG images
│   ├── chartqa_00000.jpg
│   ├── docvqa_00000.jpg
│   ├── scienceqa_00000.jpg
│   └── llava_instruct_00000.jpg
├── train.jsonl                    # Stage 2 multi-turn instruction manifest (Training)
├── val.jsonl                      # Stage 2 validation manifest (Checkpoint validation)
└── test.jsonl                     # Stage 2 held-out test manifest (Stage 4 Evaluation only)
```

> [!IMPORTANT]
> **Strict Split Isolation**: Training stages (Stages 1, 2, and 3) only see `train.jsonl` and `val.jsonl`. The `test.jsonl` split is strictly held out and reserved exclusively for post-training benchmark evaluation ([`cli/vision/evaluate.py`](file:///Users/engmare/personal-projects/crawler/cli/vision/evaluate.py)).

---

## 📝 Manifest Schema Standard

Every record in `train.jsonl`, `val.jsonl`, and `test.jsonl` adheres strictly to the following unified schema:

```json
{
  "id": "scienceqa_00000",
  "image": "output/vision/instruct/images/scienceqa_00000.jpg",
  "img_hash": "e9b4d8a1c3275f...",
  "pillar": "scienceqa",
  "source": "derek-thomas/ScienceQA",
  "source_id": "train_00000",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nWhich of these states is farthest north?\n\nChoices:\nA. West Virginia\nB. Louisiana\nC. Arizona\nD. Oklahoma"
    },
    {
      "from": "gpt",
      "value": "<think>\nTo find the answer, look at the compass rose. Look at which way the north arrow is pointing. West Virginia is farthest north.\n</think>\n\nThe correct answer is A. West Virginia."
    }
  ]
}
```

---

## 🛡️ Data Hygiene & Production Quality Guards

1. **Mandatory Full-Chain Provenance**: Every record includes both `"source"` (Hugging Face repository ID) and `"source_id"` (upstream record ID with deterministic split fallback) for complete traceability.
2. **Balanced `<think>...</think>` Reasoning**: For multiple-choice reasoning datasets (ScienceQA), internal deliberation traces are balanced at ~40% for substantive solutions (`len(solution) > 30`), while ~60% provide direct concise answers. This prevents artificial overthinking on simple visual questions.
3. **Factual Grounding Filter**: Automatically filters out speculative prompts (e.g., *"what potential activities might"*, *"imagine what could"*) from instruction datasets, keeping dialogues strictly grounded in visual facts.
4. **Punctuation & Period Hygiene**: Automatically strips trailing punctuation from choices (`.rstrip(" .!?;:")`) to prevent double-period artifacts (`..`).
5. **Categorical Casing Normalization**: Standardizes simple boolean and categorical tokens (`"yes"` $\rightarrow$ `"Yes"`, `"no"` $\rightarrow$ `"No"`).
6. **Code Fence Normalization**: Automatically replaces mislabeled HTML blocks (```` ```json\n<html> ````) with proper ```` ```html ```` fences.
7. **Image Sanity & Normalization**: Rejects corrupt or degenerate images (< 32px or aspect ratio $< 0.05$ or $> 20.0$); strictly converts to 3-channel RGB.
8. **Deduplication & Zero Leakage**: Computes MD5 hashes for all images to drop duplicate samples across datasets and asserts $\text{train\_hashes} \cap \text{val\_hashes} = \emptyset$.

---

## 💻 CLI Commands

### 1. Pre-Flight Registry Health Check (Dry Run)
Validates that every dataset endpoint in `vision_data.yaml` is accessible and streaming properly:
```bash
# Validate Stage 1 Alignment registry
PYTHONPATH=. python3 cli/vision/prepare_data.py --stage 1 --validate-only

# Validate Stage 2 Instruction Tuning registry
PYTHONPATH=. python3 cli/vision/prepare_data.py --stage 2 --validate-only
```

### 2. Stream Stage 1 Alignment Data
```bash
PYTHONPATH=. python3 cli/vision/prepare_data.py --stage 1 --max-samples 500000
```

### 3. Stream Stage 2 Instruction Data
```bash
PYTHONPATH=. python3 cli/vision/prepare_data.py --stage 2 --max-samples 200000
```

---

## 🚀 Transition to Training

Once data preparation manifests are generated:

### Step 1: Stage 1 Projector Warmup
Trains only the Multimodal Projector (~10.5M params) on Stage 1 alignment data using your aligned model checkpoint:
```bash
PYTHONPATH=. python3 cli/vision/train_projector.py \
  --preset small \
  --llm-checkpoint checkpoints/rl/best.pt \
  --output-dir checkpoints/vision/
```

### Step 2: Stage 2 Instruction Tuning (Tier B LoRA)
Unfreezes attention layers (or trains LoRA adapters) on Stage 2 instruction data:
```bash
PYTHONPATH=. python3 cli/vision/train_instruct.py \
  --tier B \
  --llm-checkpoint checkpoints/rl/best.pt \
  --projector-checkpoint checkpoints/vision/projector_stage1.pt \
  --output-dir checkpoints/vision/instruct/
```
