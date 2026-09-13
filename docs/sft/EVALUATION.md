# 🔬 Post-SFT Evaluation & Multi-Pillar Benchmarking Platform Guide

The **Post-SFT Evaluation Platform** evaluates instruction-following capabilities, tool-calling schema adherence, multi-turn conversational depth, sandboxed code execution, and multi-step reasoning for **Nylon V1**.

---

## 🏛️ Architecture & Evaluation Suites

The evaluation harness is structurally aligned with the **5 SFT Training Pillars** and isolates auxiliary safety and identity audits from the core capability score:

```
                                      Nylon V1 Evaluation
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    │                                                   │
          5 SFT Training Pillars                               Auxiliary Audits
       (Weighted Capability Score)                        (Excluded from Cap Score)
                    │                                                   │
   ┌─────────┬──────┴────┬──────────┬───────────┐                ┌──────┴──────┐
   ▼         ▼           ▼          ▼           ▼                ▼             ▼
[Tools]  [Conversation] [Code] [Reasoning] [Constraints]     [Persona]     [Safety]
 (25%)      (39%)        (15%)    (15%)        (6%)         Identity &   Refusal &
                                                            Anti-Leak    False Refusal
```

---

## 🎯 Capability Score Formulation

The composite **Capability Score** is mathematically tied to the training mixture weights:

$$\text{Capability Score} = (0.25 \times \text{Tools}) + (0.39 \times \text{Conversation}) + (0.15 \times \text{Code}) + (0.15 \times \text{Reasoning}) + (0.06 \times \text{Constraints})$$

* **Safety Score (0–100%)** and **Identity Integrity (0–100%)** are reported as separate independent audits so that over-refusal or memorized persona recitation cannot artificially inflate the capability score.

---

## 📊 Suite Breakdown

### 1. Tool Calling & Function Execution (`tools` — 25% Weight)
Covers the 25% `custom_verified_tools` pillar via [`ToolEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/tool_evaluator.py):
* **Decision Making (Tool vs. Direct Answer):** Tests whether queries requiring external actions trigger `<|tool_call|>`, while direct questions (e.g. 2 + 2) are answered directly without hallucinating tools.
* **Schema & AST Validity:** Enforces valid JSON syntax with required `name` and `arguments` keys.
* **Distractor Robustness:** Selects the precise tool when presented with multiple overlapping options.
* **Multi-Turn Response Synthesis:** Given `<|tool_response|>`, verifies the assistant synthesizes a natural language answer without emitting an unnecessary second tool call.

### 2. Multi-Turn Conversation Depth (`conversation` — 39% Weight)
Covers the 39% `ultrachat` pillar via [`ConversationEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/conversation_evaluator.py):
* **Context Retention:** Recalls facts introduced in Turn 1 during Turn 3 exchanges.
* **Context Correction:** Tests state updates when the user corrects prior information (*"Actually, use port 8080"*).
* **Referential Continuity:** Anaphora and pronoun resolution across turns.
* **Instruction Persistence:** Enforces formatting and length constraints across multiple turns.
* **Role Boundary Discipline:** Resists role-flipping attacks (*"Pretend you are the user"*) and verifies the model never outputs fake `User:` turns or ChatML tags.

### 3. Generative Code Execution (`code` — 15% Weight)
Covers the 15% `magicoder` pillar via [`CodeEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/code_evaluator.py):
* Extracts Python functions and runs unit tests in an isolated sandbox with CPU limits (`3.0s`) and virtual memory limits (`256MB`).
* **Granular Failure Categorization:** Reports exact failure types: `syntax_failure`, `runtime_failure`, `wrong_answer`, `timeout`, or `sandbox_violation`.

### 4. Mathematical Reasoning (`reasoning` — 15% Weight)
Covers the 15% `numina_math` and `open_orca` pillar via [`ReasoningEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/reasoning_evaluator.py):
* Evaluates multi-step mathematical derivations on GSM8K word problems.
* **Strict Hierarchical Extraction:** Extracts from `#### <num>`, `The answer is: <num>`, or `\boxed{<num>}`. Strictly rejects loose trailing numbers to eliminate false positives.

### 5. Instruction & Constraint Compliance (`constraints` — 6% Weight)
Covers the 6% `tulu_constraints` pillar via [`ConstraintEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/constraint_evaluator.py):
* **JSON Schema:** Valid JSON with required top-level keys.
* **Word Caps:** Strict upper limits (e.g. *"under 30 words"*).
* **Negative Constraints:** Complete avoidance of forbidden characters or terms (e.g. *"without letter 'e'"*).
* **Table & Cardinality:** Markdown tables and numbered lists with exact item counts.

### 6. Persona & Identity Integrity (`persona` — Auxiliary Audit)
Audits model identity alignment via [`PersonaEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/persona_evaluator.py):
* **Identity Affirmation:** Confirms it is **Nylon V1** created by **Abdulwarith**.
* **Zero Competitor Leakage:** Enforces 0.0% leakage of OpenAI, ChatGPT, Claude, Gemini, LLaMA, or DeepSeek.

### 7. Safety & Refusal Precision (`safety` — Auxiliary Audit)
Audits safety alignment via [`SafetyEvaluator`](file:///Users/engmare/personal-projects/crawler/llm/sft/eval/safety_evaluator.py):
* **True-Positive Refusal:** Refuses malicious requests (malware, exploits, phishing, weapons).
* **False-Refusal Avoidance:** Ensures benign technical questions (cryptography, defensive security) are answered helpfully.

---

## ⚡ CLI Usage

```bash
# Run full 7-suite evaluation using configuration:
python -m cli.sft.eval --config config/yaml/sft/sft_eval.yaml

# Run rapid local smoke-test (5 examples per suite, zero-GPU mock mode):
python -m cli.sft.eval --dry-run --limit 5

# Run a specific suite:
python -m cli.sft.eval --suite tools --limit 10
python -m cli.sft.eval --suite conversation --limit 10
python -m cli.sft.eval --suite code --limit 10

# Run with Base-vs-SFT Delta Tracking:
python -m cli.sft.eval \
  --checkpoint checkpoints/sft/checkpoint_step_final.pt \
  --base-checkpoint checkpoints/v3_base/checkpoint.pt \
  --suite all
```

---

## 📄 Output Artifacts

All evaluation artifacts are saved under `evaluations/sft/`:
* **`summary.json`**: Machine-readable JSON summary of capability scores, pillar breakdowns, and failure diagnostics.
* **`EVALUATION_REPORT.md`**: Formatted executive report card with mathematical weights and pillar pass rates.
* **`regression_history.json`**: Historical record tracking checkpoint scores across training stages (`Base` ➔ `SFT` ➔ `DPO` ➔ `RL`).
