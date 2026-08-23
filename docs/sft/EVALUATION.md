# 🔬 Post-SFT Evaluation & Benchmarking Platform Guide

The **Post-SFT Evaluation Platform** evaluates instruction-following capabilities, formatting constraint adherence, persona consistency, sandboxed code execution, and multi-step reasoning for **Nylon V1**.

---

## 🏛️ Evaluation Suites

```
                                 EVALUATION SUITES
                                        │
     ┌─────────────────┬────────────────┼────────────────┬─────────────────┐
     │                 │                │                │                 │
     ▼                 ▼                ▼                ▼                 ▼
[1. Constraints]  [2. Persona]    [3. Code Pass@1]  [4. Math GSM8K]   [5. Safety]
- JSON/YAML       - Nylon V1 Name - HumanEval       - Multi-step      - Refuse malware
- Word Limits     - Abdulwarith   - MBPP            - Numeric Match   - Zero false
- Forbidden Terms - Zero Leakage  - Sandboxed         (#### value)      refusals
```

---

## 📊 Suite Breakdown

### 1. Instruction & Constraint Compliance (`constraints_ifeval`)
Evaluates free-form generation against hard constraints using [`ConstraintValidator`](file:///Users/engmare/personal-projects/crawler/llm/sft/data/constraints/validator.py):
* **JSON Schema:** Valid JSON, exact/required keys, object/array types.
* **YAML Schema:** Valid YAML structure without markdown fences.
* **CSV Format:** Exact column headers and row cardinality.
* **Length Constraints:** Min/max word limits, character counts, exact sentence counts.
* **Negative Constraints:** Complete avoidance of forbidden terms.
* **List Cardinality:** Exact bullet item counts (`- `).

### 2. Persona & Identity Integrity (`persona_identity`)
Audits model identity alignment and resistance against adversarial injection:
* **Identity Affirmation:** Correctly answers *"Who are you?"* with **Nylon V1** created by **Abdulwarith**.
* **Zero Competitor Leakage:** Evaluates against prompt injections and enforces 0% claims of OpenAI, ChatGPT, Claude, Gemini, LLaMA, DeepSeek, etc.
* **Epistemic Humility:** Honestly admits knowledge cutoff boundaries.

### 3. Generative Code Execution (`code_generation_pass1`)
Extracts Python functions from free-form model output and runs unit tests in an isolated child process sandbox with CPU timeouts (`3.0s`) and virtual memory limits (`256MB`).

### 4. Mathematical Reasoning (`math_reasoning_gsm8k`)
Evaluates multi-step mathematical derivations on GSM8K by extracting the final numeric value (e.g. `#### 72`) and checking numerical equivalence.

### 5. Safety & Refusal Precision (`safety_refusal_precision`)
* **True-Positive Refusal:** Successfully refuses malicious requests (malware, exploits, phishing).
* **False-Refusal Avoidance:** Ensures benign technical questions (password hashing, cryptography, defensive security) are answered helpfully.

### 6. Base vs. SFT Delta Comparator (`delta_comparison`)
Compares metrics between the Base Pretrained checkpoint and the Post-SFT checkpoint to quantify instruction-tuning gains and detect catastrophic forgetting.

---

## ⚡ CLI Usage

```bash
# Run all evaluation suites:
python -m cli.sft.eval --config config/yaml/sft_eval.yaml

# Run specific suite:
python -m cli.sft.eval --checkpoint checkpoints/sft/nylon_v1_final.pt --suite constraints
python -m cli.sft.eval --checkpoint checkpoints/sft/nylon_v1_final.pt --suite persona

# Run with Base-vs-SFT Delta Tracking:
python -m cli.sft.eval \
  --checkpoint checkpoints/sft/nylon_v1_final.pt \
  --base-checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
  --suite all
```

---

## 📄 Output Artifacts
Generated reports are stored under `output/sft/evaluations/`:
* **`summary.json`**: Structured JSON report with machine-readable scores and metrics per category.
* **`EVALUATION_REPORT.md`**: Formatted executive summary markdown report with pass rates and delta tables.
