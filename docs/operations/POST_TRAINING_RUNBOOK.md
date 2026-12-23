# 🚀 Post-Training Execution & Verification Runbook (Stage 3 SFT → Stage 4 RL → Stage 5 DPO)

This runbook picks up **immediately after Stage 1 (120B Foundation) and Stage 2 (8B Annealing)** pass their benchmarks (`stage1_benchmark.yaml` and `stage2_benchmark.yaml`). It gives you the exact chronological launch order, verification commands, and pass/fail gates to turn `checkpoints/v3_specialist/v3/latest.pt` into a production-ready Nylon V1 model.

---

## Chronological Workflow

```mermaid
flowchart TD
    S2["Stage 2 Complete\n(checkpoints/v3_specialist/v3/latest.pt)"] --> S3D["1. Build SFT Dataset\n(cli.sft.data.build_dataset)"]
    S3D --> S3T["2. Train Stage 3 SFT\n(cli.sft.train.train_sft -> checkpoints/sft/)"]
    S3T --> S3E["3. Verify SFT Gate\n(cli.sft.eval + cli.generate.chat)"]
    S3E --> S4D["4. Build Verifiable RL Dataset\n(cli.rl.data.build_rl_dataset)"]
    S4D --> S4T["5. Train Stage 4 Verifiable RL\n(cli.rl.train.train_verifiable_rl -> checkpoints/rl/)"]
    S4T --> S4E["6. Verify RL Gate\n(evaluate_verifiable_rl: Pass@1 & Delta vs SFT)"]
    S4E --> S5D["7. Build DPO Preference Pairs\n(cli.dpo.data.build_dataset)"]
    S5D --> S5T["8. Train Stage 5 DPO\n(cli.dpo.train.train_dpo -> checkpoints/dpo/)"]
    S5T --> S5E["9. Verify DPO Gate & Final Release\n(cli.sft.eval + cli.generate.chat)"]
    S5E --> DEP["10. Backup & Export for API / Private Deployment"]
```

---

## Stage 3: Supervised Fine-Tuning (SFT)

**Goal:** Teach Nylon V1 clean ChatML turn-taking (`<|im_start|>` / `<|im_end|>`), helpful multi-turn conversation, refusal discipline, and structured JSON tool calls.

### 3.1 Build SFT Dataset
*(Before running, verify [`config/yaml/sft/sft_data.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/sft/sft_data.yaml) points to `output/custom_tools` — SFT balances across domains and creates its own `train` / `validation` / `test` splits.)*

```bash
PYTHONPATH=. .venv/bin/python -m cli.sft.data.build_dataset --config config/yaml/sft/sft_data.yaml
```
- **Output:** `output/sft/final/train.jsonl`, `output/sft/final/validation.jsonl`, and `output/sft/final/test.jsonl`

### 3.2 Train Stage 3 SFT
Starts from your Stage 2 annealed checkpoint (`checkpoints/v3_specialist/v3/latest.pt`):

```bash
# Single GPU:
PYTHONPATH=. .venv/bin/python -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml

# Multi-GPU (e.g. 2x or 4x GPU):
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu -m cli.sft.train.train_sft --config config/yaml/sft/sft.yaml
```
- **Configuration:** [`config/yaml/sft/sft.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/sft/sft.yaml)
- **Checkpoints Saved To:** `checkpoints/sft/checkpoint_step_final.pt`

### 3.3 Verify Stage 3 SFT (Pass/Fail Gate)
Run the dedicated 7-suite SFT evaluator (compares Stage 3 SFT against Stage 2):

```bash
PYTHONPATH=. .venv/bin/python -m cli.sft.eval --config config/yaml/sft/sft_eval.yaml
```
And do a 5-minute manual chat check:
```bash
PYTHONPATH=. .venv/bin/python -m cli.generate.chat \
  --checkpoint checkpoints/sft/checkpoint_step_final.pt \
  --tokenizer models/v3/tokenizer
```

| Check | ✅ Pass (Proceed to Stage 4 RL) | ❌ Fail (Fix Before RL) |
| :--- | :--- | :--- |
| **5-Pillar Composite Score** | Clear positive delta over Stage 2 (`conversation` 39%, `tools` 25%, `code` 15%, `reasoning` 15%, `constraints` 6%) | Flat or worse than Stage 2 |
| **Turn Stopping & Chat Quality** | Stops cleanly at `<\|im_end\|>`, answers multi-turn follow-ups without hallucinating fake `User:` turns | Loops, rambles past turn boundary, or hallucinates user turns |
| **Persona & Safety** | Identifies as Nylon (zero OpenAI/Anthropic/Meta leakage); refuses harmful prompts without over-refusing benign ones | Claims to be ChatGPT/Llama or refuses normal business questions |

*(Back up before moving on: `PYTHONPATH=. .venv/bin/python backup/backup.py --repo enigmare/v3-crawler --only checkpoints`)*

---

## Stage 4: Verifiable RL (GRPO)

**Goal:** Push tool-calling argument accuracy, zero-tool abstention, multi-step math, Python code Pass@1, and JSON constraint adherence to production reliability using automated execution verifiers.

### 4.1 Build Verifiable RL Problem Set
*(Before running, verify [`config/yaml/rl/rl_data.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/rl/rl_data.yaml) points to `output/custom_tools` — RL splits its own `train` / `val` / `test` problem sets.)*

```bash
PYTHONPATH=. .venv/bin/python cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml
```
- **Output:** `output/rl/train_problems.jsonl`, `output/rl/val_problems.jsonl`, `output/rl/test_problems.jsonl`

### 4.2 Train Stage 4 Verifiable RL
Starts from `checkpoints/sft/checkpoint_step_final.pt`:

```bash
PYTHONPATH=. .venv/bin/python -m cli.rl.train.train_verifiable_rl --config config/yaml/rl/rl.yaml
```
- **Configuration:** [`config/yaml/rl/rl.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/rl/rl.yaml)
- **Checkpoints Saved To:** `checkpoints/rl/best.pt`

### 4.3 Verify Stage 4 RL (Pass/Fail Gate)
Run the verifiable RL benchmark (measures **Pass@1 vs. Pass@3** and **delta over Stage 3 SFT** across `tools` 40%, `mathematics` 30%, `coding` 20%, `constraints` 10%):

```bash
PYTHONPATH=. .venv/bin/python -m cli.rl.evaluate.evaluate_verifiable_rl --config config/yaml/rl/rl_eval.yaml
```

| Check | ✅ Pass (Proceed to Stage 5 DPO) | ❌ Fail (Tune `kl_weight` / LR) |
| :--- | :--- | :--- |
| **Tools Pillar (40% weight)** | Measurable Pass@1 gain over SFT on schema validity, argument provenance, NGN/USD unit accuracy, and hard-negative abstention | No gain over SFT or model stops calling tools altogether |
| **Math & Code Pillars** | Positive Pass@1 delta on GSM8K & MBPP | Drops below SFT baseline |
| **Output Sanity** | Clean, readable responses with no gibberish or reward hacking | Repetitive nonsense, degenerate formatting, or collapsed outputs (increase `kl_weight`) |

*(Back up before moving on: `PYTHONPATH=. .venv/bin/python backup/backup.py --repo enigmare/v3-crawler --only checkpoints`)*

---

## Stage 5: Direct Preference Optimization (DPO)

**Goal:** Polish conversational tone, eliminate AI slop/verbosity, and lock in preference alignment without degrading the tool-execution and reasoning gains from Stage 4 RL.

### 5.1 Build DPO Preference Pairs
```bash
PYTHONPATH=. .venv/bin/python -m cli.dpo.data.build_dataset --config config/yaml/dpo/dpo_data.yaml
```
- **Output:** `output/dpo/train.jsonl` and `output/dpo/val.jsonl`

### 5.2 Train Stage 5 DPO
Starts from `checkpoints/rl/best.pt`:

```bash
# Single GPU:
PYTHONPATH=. .venv/bin/python -m cli.dpo.train.train_dpo --config config/yaml/dpo/dpo.yaml

# Multi-GPU (e.g. 2x GPU):
PYTHONPATH=. .venv/bin/torchrun --standalone --nproc_per_node=gpu -m cli.dpo.train.train_dpo --config config/yaml/dpo/dpo.yaml
```
- **Configuration:** [`config/yaml/dpo/dpo.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/dpo/dpo.yaml)
- **Checkpoints Saved To:** `checkpoints/dpo/best_checkpoint_medium_dpo.pt` and `checkpoints/dpo/checkpoint_dpo_final.pt`

### 5.3 Verify Stage 5 DPO (Final Release Gate)
Run preference + generative delta evaluation (`RL → DPO`):

```bash
# 1. Preference accuracy & reward margin on held-out DPO pairs:
PYTHONPATH=. .venv/bin/python -m cli.dpo.train.evaluate_dpo --config config/yaml/dpo/dpo_eval.yaml

# 2. Generative 7-suite delta check (RL -> DPO):
PYTHONPATH=. .venv/bin/python -m cli.sft.eval --config config/yaml/dpo/dpo_eval.yaml
```
And test live multi-turn chat:
```bash
PYTHONPATH=. .venv/bin/python -m cli.generate.chat \
  --checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt \
  --tokenizer models/v3/tokenizer
```

| Check | ✅ Pass (Ready for Commercial Deployment) | ❌ Fail (Lower LR or Shorten DPO) |
| :--- | :--- | :--- |
| **Preference Accuracy** | > 70% win-rate on `output/dpo/val.jsonl` with positive reward margin | Near 50% (random) or negative margin |
| **Zero Alignment Tax** | `tools`, `code`, and `reasoning` stay within ±1–2% of Stage 4 RL | Noticeable drop in tool calling or coding vs. RL |
| **Live Chat Polish** | Concise, direct, zero fluff ("Certainly!"), accurate Naira/kobo and JSON responses | Verbose, robotic, or repetitive |

---

## Final Step: Backup & Export for Serving

1. **Back up final Nylon V1 checkpoints and evaluation reports:**
   ```bash
   PYTHONPATH=. .venv/bin/python backup/backup.py --repo enigmare/v3-crawler --only checkpoints evaluations
   ```
2. **Export & serve via OpenAI-compatible API (Nylon Cloud / Private Deployment):**
   Follow [`docs/operations/DEPLOYMENT_AND_EXPORT.md`](file:///Users/engmare/personal-projects/crawler/docs/operations/DEPLOYMENT_AND_EXPORT.md).
